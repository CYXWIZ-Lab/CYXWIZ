// A Mel spectrogram back into sound on the ArrayFire device
// (cyxwiz/audio_dsp.h): the inverse of the feature scales, the filterbank's
// inverse, Griffin-Lim and the inverse short-time Fourier transform.

#ifndef NOMINMAX
#define NOMINMAX
#endif

#include "cyxwiz/audio_dsp.h"

#include "arrayfire_host_materialization.h"
#include "arrayfire_matmul.h"
#include "audio_dsp_internal.h"
#include "device_fft.h"

#include <arrayfire.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace cyxwiz::audio {

using detail::Cached;
using detail::kSmallestEnvelope;
using detail::OverlapAdd;
using detail::Refuse;
using detail::RequireValid;

namespace {

constexpr float kPhaseFloor = 1e-16f;  // torchaudio's, against 0 / 0
constexpr int kMaxInverseMels = 2048;  // the inverse filterbank's time grows with n_mels^3

std::string Shape(const af::array& a) {
    return std::to_string(a.dims(0)) + " x " + std::to_string(a.dims(1)) + " x " + std::to_string(a.dims(2));
}

// (rows, frames, clips) with `rows` rows, `what` naming it and `from` the
// setting that gives the rows.
void RequireRows(const af::array& a, dim_t rows, const std::string& what, const std::string& from) {
    if (a.isempty()) Refuse(what + " is empty");
    if (a.dims(3) != 1) Refuse(what + " must be (rows, frames, clips)");
    if (a.dims(0) != rows)
        Refuse(what + " is " + Shape(a) + " (rows, frames, clips); " + from + " gives " +
               std::to_string(rows) + " rows");
}

void RequireReal(const af::array& a, const std::string& what) {
    if (!a.isfloating() || a.iscomplex()) Refuse(what + " must hold real floating-point values");
}

// ---- Inverse STFT ----

// Why settings cannot come back, in the words of every function that says so.
std::string HopTooLong(const AudioFeatureSpec& spec) {
    return "hop_length (" + std::to_string(spec.HopLength()) + ") must not be larger than win_length (" +
           std::to_string(spec.WinLength()) + ") to go back to sound: samples between two frames would be lost";
}

std::string WindowsAddUpToNothing(const AudioFeatureSpec& spec) {
    return "the windows add up to 0 at some samples (n_fft " + std::to_string(spec.n_fft) + ", win_length " +
           std::to_string(spec.WinLength()) + ", hop_length " + std::to_string(spec.HopLength()) +
           (spec.center ? "" : ", no center") + "), which cannot come back; use a smaller hop" +
           (spec.center ? "" : " or center");
}

// FftWindow's values squared, on the host in float64.
std::vector<double> SquaredWindow(const AudioFeatureSpec& spec) {
    const int length = spec.WinLength(), left = (spec.n_fft - length) / 2;
    std::vector<double> squares(static_cast<size_t>(spec.n_fft), 0.0);
    for (int i = 0; i < length; ++i) {
        const double c = std::cos(2.0 * 3.14159265358979323846 * i / length);
        const double v = spec.window == WindowType::Rectangular || length == 1 ? 1.0
                         : spec.window == WindowType::Hann                     ? 0.5 - 0.5 * c
                                                                               : 0.54 - 0.46 * c;
        squares[static_cast<size_t>(left + i)] = v * v;
    }
    return squares;
}

// What torch.istft cuts from the frames added up: `kept` samples from `first`,
// then zeros up to `length`; `envelope` (kept) is the windows' squares added up
// there, the same for every clip and every Griffin-Lim step.
struct Cut {
    dim_t first = 0;
    dim_t kept = 0;
    dim_t length = 0;
    af::array envelope;
};

Cut CutOf(const AudioFeatureSpec& spec, dim_t frames, int64_t length) {
    if (length < 0) Refuse("the length must be 0 (every sample of the frames) or more, not " + std::to_string(length));
    const dim_t n_fft = spec.n_fft, hop = spec.HopLength();
    if (hop > spec.WinLength()) Refuse(HopTooLong(spec));
    const dim_t samples = n_fft + hop * (frames - 1);
    Cut cut;
    cut.first = spec.center ? n_fft / 2 : 0;
    cut.length = length > 0 ? static_cast<dim_t>(length) : samples - 2 * cut.first;
    if (cut.length < 1) Refuse("one frame with center holds no sample of its own; give a length");
    cut.kept = std::min(cut.length, samples - cut.first);
    const af::array window = FftWindow(spec);
    const af::array squares = OverlapAdd(af::tile(window * window, 1, static_cast<unsigned>(frames)), hop);
    cut.envelope = squares(af::seq(static_cast<double>(cut.first), static_cast<double>(cut.first + cut.kept - 1)));
    cut.envelope.eval();
    if (af::min<float>(cut.envelope) < kSmallestEnvelope) Refuse(WindowsAddUpToNothing(spec));
    return cut;
}

// torch.istft over a cut already made.
af::array Synthesise(const af::array& spectra, const AudioFeatureSpec& spec, const Cut& cut) {
    const auto frames = static_cast<unsigned>(spectra.dims(1)), clips = static_cast<unsigned>(spectra.dims(2));
    const af::array framed = DeviceIrfft(spectra, spec.n_fft) * af::tile(FftWindow(spec), 1, frames, clips);
    const af::array added = OverlapAdd(framed, spec.HopLength());
    const af::array sound =
        added(af::seq(static_cast<double>(cut.first), static_cast<double>(cut.first + cut.kept - 1)), af::span) /
        af::tile(cut.envelope, 1, clips);
    if (cut.kept == cut.length) return sound;
    return af::join(0, sound, af::constant(0.0f, cut.length - cut.kept, clips, f32));
}

// ---- Inverse mel filterbank ----

// The eigenvalues and eigenvectors (row k of `vectors`, n values) of a
// symmetric tridiagonal matrix, `diagonal` (n) and `beside` (n - 1): the
// implicitly shifted QR algorithm (Golub and Van Loan, Matrix Computations,
// 8.3), in float64. The values come back in `diagonal`, in no order.
void TridiagonalEigen(std::vector<double>& diagonal, std::vector<double>& beside, std::vector<double>& vectors) {
    const size_t n = diagonal.size();
    vectors.assign(n * n, 0.0);
    for (size_t i = 0; i < n; ++i) vectors[i * n + i] = 1.0;
    double largest = 0.0;
    for (const double v : diagonal) largest = std::max(largest, std::abs(v));
    for (const double v : beside) largest = std::max(largest, std::abs(v));
    const double negligible = std::numeric_limits<double>::epsilon() * largest;
    size_t steps = 0;
    for (size_t last = n - 1; last > 0;) {
        if (std::abs(beside[last - 1]) <= negligible) {
            --last;
            continue;
        }
        if (++steps > 60 * n) throw std::runtime_error("audio DSP: the mel filterbank's eigenvalues did not converge");
        size_t first = last - 1;
        while (first > 0 && std::abs(beside[first - 1]) > negligible) --first;
        // Wilkinson's shift, then the bulge chased from `first` to `last`.
        const double half = (diagonal[last - 1] - diagonal[last]) / 2.0, b = beside[last - 1];
        const double shift = diagonal[last] - b * b / (half + std::copysign(std::hypot(half, b), half));
        double x = diagonal[first] - shift, z = beside[first];
        for (size_t k = first; k < last; ++k) {
            const double r = std::hypot(x, z);
            const double c = r > 0.0 ? x / r : 1.0, s = r > 0.0 ? z / r : 0.0;
            if (k > first) beside[k - 1] = r;
            const double p = diagonal[k], q = beside[k], w = diagonal[k + 1];
            diagonal[k] = c * c * p + 2.0 * c * s * q + s * s * w;
            diagonal[k + 1] = s * s * p - 2.0 * c * s * q + c * c * w;
            beside[k] = c * s * (w - p) + (c * c - s * s) * q;
            x = beside[k];
            if (k + 1 < last) {
                z = s * beside[k + 1];
                beside[k + 1] *= c;
            }
            for (size_t i = 0; i < n; ++i) {
                const double u = vectors[k * n + i], v = vectors[(k + 1) * n + i];
                vectors[k * n + i] = c * u + s * v;
                vectors[(k + 1) * n + i] = c * v - s * u;
            }
        }
    }
}

// The pseudo-inverse of the transposed filterbank F' (n_mels, bins): (bins,
// n_mels), F (F' F)^+, the least-squares solution of least norm. F' F is
// tridiagonal (a triangle ends where the next but one starts), and small
// (n_mels x n_mels): made on the host in float64, once per spec and device.
// Singular values up to float32's epsilon x max(bins, n_mels) of the largest
// count as 0, as torch.linalg.pinv and lstsq do, so all-zero and dependent
// bands give no huge values.
af::array InverseFilterbank(const AudioFeatureSpec& spec) {
    return Cached("inverse mel " + detail::MelParameters(spec), [&]() {
        const af::array table = MelFilterbank(spec);
        const auto bins = static_cast<size_t>(table.dims(0)), n = static_cast<size_t>(table.dims(1));
        std::vector<float> filters(bins * n);  // band by band
        MaterializeArrayFireToHost(table, filters.data(), ArrayFireHostSyncCategory::OutputMaterialization,
                                   "audio inverse mel filterbank", "arrayfire_column_major");
        std::vector<double> values(n, 0.0), beside(n - 1, 0.0), vectors;
        for (size_t m = 0; m < n; ++m)
            for (size_t b = 0; b < bins; ++b) {
                const double v = filters[m * bins + b];
                values[m] += v * v;
                if (m + 1 < n) beside[m] += v * filters[(m + 1) * bins + b];
            }
        TridiagonalEigen(values, beside, vectors);
        const double largest = *std::max_element(values.begin(), values.end());
        const double ratio = std::numeric_limits<float>::epsilon() * static_cast<double>(std::max(bins, n));
        // (F' F)^+ = the sum of v v' / value over the values kept.
        std::vector<double> inner(n * n, 0.0);
        for (size_t k = 0; k < n; ++k) {
            if (values[k] <= ratio * ratio * largest) continue;
            const double* const v = &vectors[k * n];
            for (size_t i = 0; i < n; ++i) {
                const double scaled = v[i] / values[k];
                for (size_t j = 0; j < n; ++j) inner[i * n + j] += scaled * v[j];
            }
        }
        std::vector<double> inverse(bins * n, 0.0);
        for (size_t m = 0; m < n; ++m)
            for (size_t b = 0; b < bins; ++b) {
                const double filter = filters[m * bins + b];
                if (filter == 0.0) continue;  // a bin is in two bands at most
                for (size_t j = 0; j < n; ++j) inverse[j * bins + b] += filter * inner[m * n + j];
            }
        std::vector<float> narrow(inverse.size());
        std::transform(inverse.begin(), inverse.end(), narrow.begin(), [](double v) { return static_cast<float>(v); });
        return af::array(static_cast<dim_t>(bins), static_cast<dim_t>(n), narrow.data());
    });
}

}  // namespace

af::array detail::OverlapAdd(const af::array& framed, dim_t hop) {
    const dim_t size = framed.dims(0), clips = framed.dims(2);
    const dim_t samples = size + hop * (framed.dims(1) - 1);
    return af::moddims(af::wrap(framed, samples, 1, size, 1, hop, 1, 0, 0, true), samples, clips);
}

std::string ValidateInverseStft(const AudioFeatureSpec& spec) {
    const std::string error = ValidateSpec(spec);
    if (!error.empty()) return error;
    const int64_t n_fft = spec.n_fft, hop = spec.HopLength(), pad = spec.center ? n_fft / 2 : 0;
    if (hop > spec.WinLength()) return HopTooLong(spec);
    const std::vector<double> squares = SquaredWindow(spec);
    const auto square = [&](int64_t at) { return at >= 0 && at < n_fft ? squares[static_cast<size_t>(at)] : 0.0; };
    // The longest clips of one frame and of so many that a sample lies in every
    // frame that can hold it: between them they have a clip's start, its middle
    // and the longest end after a last frame's centre.
    for (const int64_t frames : {int64_t{1}, n_fft / hop + 2}) {
        const int64_t reached = n_fft + hop * (frames - 1);
        const int64_t end = std::min(reached, pad + frames * hop + n_fft - 2 * pad - 1);
        std::vector<double> sums(static_cast<size_t>(end));
        for (int64_t at = 0; at < end; ++at) {
            // The frame that starts here comes in, the one after the last goes out.
            double sum = square(at) - square(at - frames * hop);
            if (at >= hop) sum += sums[static_cast<size_t>(at - hop)];
            sums[static_cast<size_t>(at)] = sum;
            if (at >= pad && sum < kSmallestEnvelope) return WindowsAddUpToNothing(spec);
        }
    }
    return {};
}

af::array InverseStft(const af::array& spectra, const AudioFeatureSpec& spec, int64_t length) {
    RequireValid(spec);
    RequireRows(spectra, spec.Bins(), "the spectrum", "n_fft " + std::to_string(spec.n_fft));
    if (!spectra.iscomplex()) Refuse("the spectrum must hold complex values, as Stft gives");
    return Synthesise(spectra.as(c32), spec, CutOf(spec, spectra.dims(1), length));
}

af::array UnscaleFeatures(const af::array& features, const AudioFeatureSpec& spec) {
    RequireValid(spec);
    RequireReal(features, "the features");
    switch (spec.scale) {
        case FeatureScale::Linear:
            return features;
        case FeatureScale::Log:
            return af::exp(features.as(f32));
        case FeatureScale::Decibel:
            if (spec.power != 1.0f && spec.power != 2.0f)
                Refuse("decibels need power 2 (10 log10) or power 1 (20 log10), not " + std::to_string(spec.power));
            return af::pow(10.0f, features.as(f32) / (spec.power == 2.0f ? 10.0f : 20.0f));
    }
    Refuse("unknown feature scale");
    return features;
}

af::array InverseMelScale(const af::array& mel, const AudioFeatureSpec& spec, int refine_steps) {
    RequireValid(spec);
    if (spec.n_mels > kMaxInverseMels)
        Refuse("the inverse of the mel scale takes at most " + std::to_string(kMaxInverseMels) + " mels, not " +
               std::to_string(spec.n_mels));
    if (refine_steps < 0) Refuse("refine_steps must be 0 or more, not " + std::to_string(refine_steps));
    RequireRows(mel, spec.n_mels, "the mel spectrogram", "n_mels");
    RequireReal(mel, "the mel spectrogram");
    const dim_t bins = spec.Bins(), frames = mel.dims(1), clips = mel.dims(2);
    const af::array target = af::moddims(mel.as(f32), spec.n_mels, frames * clips);
    if (af::anyTrue<bool>(af::isNaN(target) || af::isInf(target)))
        Refuse("the mel spectrogram holds values that are not finite numbers");

    af::array power = af::max(DeviceMatMul(InverseFilterbank(spec), target), 0.0);
    if (refine_steps > 0) {
        const af::array filters = MelFilterbank(spec);
        // F M over F F' S: both 0 or more, so S stays 0 or more. A value of 0
        // could never grow, so each frame starts from a millionth of its largest.
        const af::array wanted = DeviceMatMul(filters, af::max(target, 0.0));
        wanted.eval();
        power = af::max(power, af::tile(af::max(power, 0) * 1e-6f, static_cast<unsigned>(bins)));
        for (int step = 0; step < refine_steps; ++step) {
            const af::array given = DeviceMatMul(filters, DeviceMatMulTN(filters, power));
            power = af::select(given > 0.0f, power * (wanted / given), 0.0);
            power.eval();
        }
    }
    return af::moddims(power, bins, frames, clips);
}

af::array GriffinLim(const af::array& magnitudes, const AudioFeatureSpec& spec, int steps, float momentum,
                     int64_t length, const GriffinLimCallback& on_step) {
    RequireValid(spec);
    if (steps < 0) Refuse("the Griffin-Lim steps must be 0 or more, not " + std::to_string(steps));
    if (!(momentum >= 0.0f && momentum < 1.0f))
        Refuse("the Griffin-Lim momentum must be 0 or more and below 1, not " + std::to_string(momentum));
    RequireRows(magnitudes, spec.Bins(), "the spectrogram", "n_fft " + std::to_string(spec.n_fft));
    RequireReal(magnitudes, "the spectrogram");
    const af::array given = magnitudes.as(f32);
    if (af::anyTrue<bool>(af::isNaN(given) || af::isInf(given) || given < 0.0f))
        Refuse("the spectrogram holds values that are negative or not finite numbers");
    const dim_t frames = given.dims(1);
    const Cut cut = CutOf(spec, frames, length);
    if (steps > 0 && FrameCount(spec, cut.length) != frames)
        Refuse("a clip of " + std::to_string(cut.length) + " samples has " +
               std::to_string(FrameCount(spec, cut.length)) + " frames with these settings; the spectrogram has " +
               std::to_string(frames));

    const af::array magnitude = spec.power == 1.0f   ? given
                                : spec.power == 2.0f ? af::sqrt(given)
                                                     : af::pow(given, 1.0f / spec.power);
    // torchaudio's fast Griffin-Lim: the phase of the last sound's spectrum,
    // less `carry` times the one before.
    const float carry = static_cast<float>(static_cast<double>(momentum) / (1.0 + static_cast<double>(momentum)));
    af::array spectra = af::complex(magnitude, af::constant(0.0f, magnitude.dims(), f32));
    af::array previous;
    for (int step = 0; step < steps; ++step) {
        if (on_step) {
            // ArrayFire queues its work: without the wait every call would
            // come at once, and a stop would save nothing.
            af::sync();
            if (!on_step(step, steps)) return af::array();
        }
        af::array rebuilt = Stft(Synthesise(spectra, spec, cut), spec);
        rebuilt.eval();
        const af::array phase = step > 0 && carry > 0.0f ? rebuilt - carry * previous : rebuilt;
        spectra = phase * (magnitude / (af::abs(phase) + kPhaseFloor));
        spectra.eval();
        previous = rebuilt;
    }
    return Synthesise(spectra, spec, cut);
}

af::array MelToAudio(const af::array& features, const AudioFeatureSpec& spec, const MelToAudioOptions& options,
                     int64_t length) {
    const af::array spectrogram = InverseMelScale(UnscaleFeatures(features, spec), spec, options.refine_steps);
    return GriffinLim(spectrogram, spec, options.griffin_lim_steps, options.momentum, length,
                      options.on_step);
}

}  // namespace cyxwiz::audio
