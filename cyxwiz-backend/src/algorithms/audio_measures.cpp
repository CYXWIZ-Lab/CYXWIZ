// Values measured from waveforms and spectrograms on the ArrayFire device
// (cyxwiz/audio_dsp.h): PCEN, chroma, and one value per frame: RMS energy,
// zero-crossing rate, spectral centroid, bandwidth and rolloff.

#ifndef NOMINMAX
#define NOMINMAX
#endif

#include "cyxwiz/audio_dsp.h"

#include "arrayfire_matmul.h"
#include "audio_dsp_internal.h"

#include <arrayfire.h>

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

namespace cyxwiz::audio {

using detail::AsClips;
using detail::Cached;
using detail::Refuse;
using detail::RequireValid;

namespace {

constexpr float kSilentSample = 1e-10f;  // librosa's zero_crossings threshold
constexpr int kMaxChroma = 1 << 10;

af::seq Rows(dim_t first, dim_t last) { return af::seq(static_cast<double>(first), static_cast<double>(last)); }

// Real float32 (rows, frames, clips).
af::array AsFeatures(const af::array& features, const char* what) {
    if (features.isempty()) Refuse(std::string(what) + " is empty");
    if (!features.isfloating() || features.iscomplex()) Refuse(std::string(what) + " must hold real floating-point values");
    if (features.dims(3) != 1) Refuse(std::string(what) + " must be (rows, frames, clips)");
    return features.type() == f32 ? features : features.as(f32);
}

af::array AsSpectrogram(const af::array& spectrogram, const AudioFeatureSpec& spec) {
    RequireValid(spec);
    const af::array out = AsFeatures(spectrogram, "the spectrogram");
    if (out.dims(0) != spec.Bins())
        Refuse("the spectrogram has " + std::to_string(out.dims(0)) + " bins; n_fft " + std::to_string(spec.n_fft) +
               " gives " + std::to_string(spec.Bins()));
    return out;
}

// One row repeated for every row of `like`.
af::array Down(const af::array& row, const af::array& like) { return af::tile(row, static_cast<unsigned>(like.dims(0))); }

// The frequency of each bin in Hz, in the shape of `like`.
af::array Frequencies(const af::array& like, const AudioFeatureSpec& spec) {
    return af::range(like.dims(), 0, f32) * static_cast<float>(static_cast<double>(spec.sample_rate) / spec.n_fft);
}

// value / total, 0 where total is not above 0.
af::array Share(const af::array& value, const af::array& total) {
    return af::select(total > 0.0f, value / total, 0.0);
}

af::array CentroidOf(const af::array& s, const af::array& total, const AudioFeatureSpec& spec) {
    return Share(af::sum(s * Frequencies(s, spec), 0), total);
}

}  // namespace

// ---- PCEN ----

std::string ValidatePcen(const PcenSpec& pcen) {
    const auto number = [](float v) { return std::isfinite(v); };
    if (!(number(pcen.gain) && pcen.gain >= 0.0f))
        return "PCEN's gain must be 0 or more (" + std::to_string(pcen.gain) + ")";
    if (!(number(pcen.bias) && pcen.bias >= 0.0f))
        return "PCEN's bias must be 0 or more (" + std::to_string(pcen.bias) + ")";
    if (!(number(pcen.power) && pcen.power > 0.0f))
        return "PCEN's power must be above 0 (" + std::to_string(pcen.power) + ")";
    if (!(number(pcen.time_constant) && pcen.time_constant > 0.0f))
        return "PCEN's time constant must be above 0 seconds (" + std::to_string(pcen.time_constant) + ")";
    if (!(number(pcen.epsilon) && pcen.epsilon > 0.0f))
        return "PCEN's epsilon must be above 0 (" + std::to_string(pcen.epsilon) + ")";
    // In silence the energies are divided by epsilon^gain: e^85 is the last
    // whole power of e below float32's largest number with room to spare.
    if (-static_cast<double>(pcen.gain) * std::log(static_cast<double>(pcen.epsilon)) > 85.0)
        return "PCEN's gain " + std::to_string(pcen.gain) +
               " is too large for its epsilon: silence would be raised past the largest number. Lower the gain or "
               "raise the epsilon";
    return {};
}

af::array Pcen(const af::array& features, const AudioFeatureSpec& spec, const PcenSpec& pcen) {
    RequireValid(spec);
    const std::string error = ValidatePcen(pcen);
    if (!error.empty()) Refuse(error);
    const af::array energies = AsFeatures(features, "PCEN's input");
    const dim_t rows = energies.dims(0), frames = energies.dims(1), clips = energies.dims(2);

    // The smoother's weight for a new frame, from the time constant in frames.
    const double t = static_cast<double>(pcen.time_constant) * spec.sample_rate / spec.HopLength();
    // Rationalize the numerator. Subtracting 1 from sqrt(1+4t^2)
    // loses the update entirely for short time constants (w tends to 1).
    const double weight = 2.0 / (std::sqrt(1.0 + 4.0 * t * t) + 1.0);

    // M(f) = (1 - w) M(f - 1) + w E(f), M(0) = E(0), without a loop over
    // frames: after pass k a value holds its last 2^k terms, all of them 0 or
    // more, so nothing cancels.
    af::array smooth = frames == 1 ? energies
                                   : af::join(1, energies(af::span, Rows(0, 0), af::span),
                                              static_cast<float>(weight) *
                                                  energies(af::span, Rows(1, frames - 1), af::span));
    double fade = 1.0 - weight;
    for (dim_t back = 1; back < frames && static_cast<float>(fade) > 0.0f; back *= 2) {
        const af::array earlier = af::join(1, af::constant(0.0f, rows, back, clips, f32),
                                           smooth(af::span, Rows(0, frames - 1 - back), af::span));
        smooth = smooth + static_cast<float>(fade) * earlier;
        smooth.eval();
        fade *= fade;
    }

    // (E / (eps + M)^gain + bias)^power - bias^power, in the form that keeps
    // its digits when the first term is small.
    const float eps = pcen.epsilon;
    const af::array level =
        energies * af::exp(-pcen.gain * (static_cast<float>(std::log(static_cast<double>(eps))) + af::log1p(smooth / eps)));
    if (pcen.bias == 0.0f) return af::pow(level, pcen.power);
    return static_cast<float>(std::pow(static_cast<double>(pcen.bias), static_cast<double>(pcen.power))) *
           af::expm1(pcen.power * af::log1p(level / pcen.bias));
}

// ---- Chroma ----

af::array ChromaFilterbank(const AudioFeatureSpec& spec, int n_chroma, float tuning) {
    RequireValid(spec);
    if (n_chroma < 1 || n_chroma > kMaxChroma)
        Refuse("n_chroma must be 1 .. " + std::to_string(kMaxChroma) + " (" + std::to_string(n_chroma) + ")");
    if (!std::isfinite(tuning)) Refuse("the tuning must be a number");
    const std::string key = "chroma " + std::to_string(n_chroma) + " " + std::to_string(tuning) + " " +
                            std::to_string(spec.n_fft) + " " + std::to_string(spec.sample_rate);
    return Cached(key, [&]() {
        // librosa.filters.chroma (octwidth 2, ctroct 5, norm 2, base C) in float64.
        const int bins = spec.Bins(), n = n_chroma;
        const double a0 = 440.0 * std::pow(2.0, static_cast<double>(tuning) / n) / 16.0;  // 27.5 Hz untuned
        // The bin's pitch in chroma steps above A0; bin 0 is put 1.5 octaves
        // under bin 1.
        const auto pitch = [&](int k) {
            const double hz = static_cast<double>(spec.sample_rate) * std::max(1, k) / spec.n_fft;
            return n * std::log2(hz / a0) - (k == 0 ? 1.5 * n : 0.0);
        };
        const double half = std::nearbyint(n / 2.0);
        const int shift = 3 * (n / 12);  // from A to C
        std::vector<float> table(static_cast<size_t>(bins) * static_cast<size_t>(n));
        std::vector<double> bumps(static_cast<size_t>(n));
        for (int k = 0; k < bins; ++k) {
            const double at = pitch(k);
            const double width = k + 1 < spec.n_fft ? std::max(pitch(k + 1) - at, 1.0) : 1.0;
            double squares = 0.0;
            for (int c = 0; c < n; ++c) {
                const double off = at - c + half;
                const double distance = off - n * std::floor(off / n) - half;  // -n / 2 .. n / 2
                bumps[static_cast<size_t>(c)] = std::exp(-0.5 * std::pow(2.0 * distance / width, 2));
                squares += bumps[static_cast<size_t>(c)] * bumps[static_cast<size_t>(c)];
            }
            const double octave = std::exp(-0.5 * std::pow((at / n - 5.0) / 2.0, 2));  // most weight 5 octaves above A0
            for (int c = 0; c < n; ++c)
                table[static_cast<size_t>(c) * bins + k] =
                    static_cast<float>(bumps[static_cast<size_t>((c + shift) % n)] / std::sqrt(squares) * octave);
        }
        return af::array(static_cast<dim_t>(bins), static_cast<dim_t>(n), table.data());
    });
}

af::array ChromaSpectrogram(const af::array& spectrogram, const AudioFeatureSpec& spec, int n_chroma, float tuning) {
    const af::array s = AsSpectrogram(spectrogram, spec);
    const af::array table = ChromaFilterbank(spec, n_chroma, tuning);
    const dim_t frames = s.dims(1), clips = s.dims(2);
    const af::array raw =
        af::moddims(DeviceMatMulTN(table, af::moddims(s, s.dims(0), frames * clips)), n_chroma, frames, clips);
    const af::array largest = af::max(raw, 0);  // each frame's
    return Share(raw, Down(largest, raw));
}

// ---- One value per frame ----

af::array RmsEnergy(const af::array& waveforms, const AudioFeatureSpec& spec) {
    RequireValid(spec);
    dim_t frames = 0;
    const af::array padded = detail::PaddedClips(AsClips(waveforms), spec, frames);
    return detail::InFrameBlocks(padded, frames, spec.n_fft, spec.HopLength(), [](const af::array& framed) -> af::array {
        return af::sqrt(af::sum(framed * framed, 0) / static_cast<float>(framed.dims(0)));
    });
}

af::array ZeroCrossingRate(const af::array& waveforms, const AudioFeatureSpec& spec) {
    RequireValid(spec);
    dim_t frames = 0;
    const af::array padded = detail::PaddedClips(AsClips(waveforms), spec, frames);
    return detail::InFrameBlocks(padded, frames, spec.n_fft, spec.HopLength(), [](const af::array& framed) -> af::array {
        const dim_t size = framed.dims(0);
        const af::array below = (framed < -kSilentSample).as(s32);
        const af::array changes =
            below(Rows(1, size - 1), af::span, af::span) != below(Rows(0, size - 2), af::span, af::span);
        return af::sum(changes.as(f32), 0) / static_cast<float>(size);
    });
}

af::array SpectralCentroid(const af::array& spectrogram, const AudioFeatureSpec& spec) {
    const af::array s = AsSpectrogram(spectrogram, spec);
    return CentroidOf(s, af::sum(s, 0), spec);
}

af::array SpectralBandwidth(const af::array& spectrogram, const AudioFeatureSpec& spec) {
    const af::array s = AsSpectrogram(spectrogram, spec);
    const af::array total = af::sum(s, 0);
    const af::array away = Frequencies(s, spec) - Down(CentroidOf(s, total, spec), s);
    return af::sqrt(Share(af::sum(s * away * away, 0), total));
}

af::array SpectralRolloff(const af::array& spectrogram, const AudioFeatureSpec& spec, float share) {
    if (!(share > 0.0f && share < 1.0f))
        Refuse("the rolloff's share must lie between 0 and 1 (" + std::to_string(share) + ")");
    const af::array s = AsSpectrogram(spectrogram, spec);
    // The first bin where the sum so far reaches the share: as many bins as
    // stay under it.
    const af::array so_far = af::accum(s, 0);
    const dim_t last = s.dims(0) - 1;
    const af::array wanted = share * so_far(Rows(last, last), af::span, af::span);
    const af::array bin = af::sum((so_far < Down(wanted, s)).as(f32), 0);
    return bin * static_cast<float>(static_cast<double>(spec.sample_rate) / spec.n_fft);
}

}  // namespace cyxwiz::audio
