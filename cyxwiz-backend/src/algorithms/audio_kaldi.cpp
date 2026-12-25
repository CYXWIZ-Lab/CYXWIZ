// Kaldi's log mel filterbank features, as torchaudio.compliance.kaldi.fbank
// computes them, and pre-emphasis, on the ArrayFire device (cyxwiz/audio_dsp.h).

#ifndef NOMINMAX
#define NOMINMAX
#endif

#include "cyxwiz/audio_dsp.h"

#include "arrayfire_matmul.h"
#include "audio_dsp_internal.h"

#include <arrayfire.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <string>
#include <vector>

namespace cyxwiz::audio {

using detail::AsClips;
using detail::Cached;
using detail::PerClip;
using detail::Refuse;

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr int kMaxFrame = 1 << 20;
constexpr int kMaxMels = 1 << 16;

// Samples in `ms` milliseconds, cut to a whole number in Kaldi's order of
// multiplication (22050 Hz x 25 ms: 551).
double SamplesIn(int sample_rate, double ms) { return std::trunc(sample_rate * ms * 0.001); }

af::seq Rows(dim_t first, dim_t last) { return af::seq(static_cast<double>(first), static_cast<double>(last)); }

double HzToMel(double hz) { return 1127.0 * std::log(1.0 + hz / 700.0); }

std::string FrameParameters(const KaldiFbankSpec& spec) {
    return std::to_string(static_cast<int>(spec.window)) + " " + std::to_string(spec.FrameLength());
}

// The window (FrameLength): the symmetric forms (the last sample equals the
// first), not the periodic ones of AudioFeatureSpec.
af::array FrameWindow(const KaldiFbankSpec& spec) {
    return Cached("kaldi window " + FrameParameters(spec), [&]() {
        const int length = spec.FrameLength();
        std::vector<float> window(static_cast<size_t>(length));
        for (int i = 0; i < length; ++i) {
            const double c = std::cos(2.0 * kPi * i / (length - 1));
            double w = 1.0;
            switch (spec.window) {
                case KaldiWindow::Povey: w = std::pow(0.5 - 0.5 * c, 0.85); break;
                case KaldiWindow::Hann: w = 0.5 - 0.5 * c; break;
                case KaldiWindow::Hamming: w = 0.54 - 0.46 * c; break;
                case KaldiWindow::Rectangular: break;
            }
            window[static_cast<size_t>(i)] = static_cast<float>(w);
        }
        return af::array(static_cast<dim_t>(length), window.data());
    });
}

// (bins, n_mels), made on the host in float64: triangles in Kaldi's mel scale,
// the Nyquist bin in none of them.
af::array FrameFilterbank(const KaldiFbankSpec& spec) {
    const std::string key = "kaldi mel " + std::to_string(spec.FftSize()) + " " + std::to_string(spec.sample_rate) + " " +
                            std::to_string(spec.n_mels) + " " + std::to_string(spec.f_min) + " " +
                            std::to_string(spec.FMax());
    return Cached(key, [&]() {
        const int size = spec.FftSize(), bins = size / 2 + 1;
        std::vector<float> table(static_cast<size_t>(bins) * static_cast<size_t>(spec.n_mels), 0.0f);
        const double low = HzToMel(spec.f_min);
        const double step = (HzToMel(spec.FMax()) - low) / (spec.n_mels + 1);
        for (int k = 0; k < size / 2; ++k) {
            const double mel = HzToMel(static_cast<double>(spec.sample_rate) * k / size);
            for (int m = 0; m < spec.n_mels; ++m) {
                const double up = (mel - (low + m * step)) / step;
                const double down = ((low + (m + 2) * step) - mel) / step;
                table[static_cast<size_t>(m) * bins + k] = static_cast<float>(std::max(0.0, std::min(up, down)));
            }
        }
        return af::array(static_cast<dim_t>(bins), static_cast<dim_t>(spec.n_mels), table.data());
    });
}

// The log mel energies of framed samples (FrameLength, n, clips): (n_mels, n,
// clips).
af::array FrameEnergies(const af::array& framed, const KaldiFbankSpec& spec) {
    const dim_t length = framed.dims(0), n = framed.dims(1), clips = framed.dims(2);
    const auto down = [length](const af::array& row) { return af::tile(row, static_cast<unsigned>(length)); };
    af::array x = framed;
    if (spec.remove_dc_offset) x = x - down(af::sum(x, 0) / static_cast<float>(length));
    if (spec.preemphasis != 0.0f) {
        x.eval();
        // Within the frame: the first sample is taken from itself.
        const af::array before =
            af::join(0, x(Rows(0, 0), af::span, af::span), x(Rows(0, length - 2), af::span, af::span));
        x = x - spec.preemphasis * before;
    }
    x = x * af::tile(FrameWindow(spec), 1, static_cast<unsigned>(n), static_cast<unsigned>(clips));
    const dim_t size = spec.FftSize();
    if (size > length) x = af::join(0, x, af::constant(0.0f, size - length, n, clips, f32));
    const af::array spectrum = DeviceRfft(x);
    const af::array re = af::real(spectrum), im = af::imag(spectrum);
    const af::array power = spec.use_power ? re * re + im * im : af::sqrt(re * re + im * im);
    const af::array mel = DeviceMatMulTN(FrameFilterbank(spec), af::moddims(power, size / 2 + 1, n * clips));
    const af::array energies = af::moddims(mel, spec.n_mels, n, clips);
    return spec.use_log ? af::log(af::max(energies, static_cast<double>(std::numeric_limits<float>::epsilon())))
                        : energies;
}

// The features of clips whose own samples are `own` (1, clips) s32; every
// frame of the batch, also those after a clip's own.
af::array EveryFrame(const af::array& clips, const af::array& own, const KaldiFbankSpec& spec) {
    const dim_t samples = clips.dims(0);
    const auto frames = static_cast<dim_t>(KaldiFrameCount(spec, samples));
    const dim_t length = spec.FrameLength(), shift = spec.FrameShift();
    if (frames < 1)
        Refuse("a clip of " + std::to_string(samples) + " samples is too short: " +
               (spec.snip_edges ? "a frame of " + std::to_string(spec.frame_length_ms) + " ms needs " +
                                      std::to_string(length)
                                : "a frame every " + std::to_string(spec.frame_shift_ms) + " ms needs " +
                                      std::to_string(shift - shift / 2)));
    const af::array signals = spec.snip_edges ? clips
                                              : detail::MirrorOwn(clips, own, length / 2 - shift / 2,
                                                                  (frames - 1) * shift + length, true);
    return detail::InFrameBlocks(signals, frames, length, shift,
                                 [&spec](const af::array& framed) -> af::array { return FrameEnergies(framed, spec); });
}

void RequireValid(const KaldiFbankSpec& spec) {
    const std::string error = ValidateKaldiFbank(spec);
    if (!error.empty()) Refuse(error);
}

}  // namespace

int KaldiFbankSpec::FrameLength() const { return static_cast<int>(SamplesIn(sample_rate, frame_length_ms)); }
int KaldiFbankSpec::FrameShift() const { return static_cast<int>(SamplesIn(sample_rate, frame_shift_ms)); }
int KaldiFbankSpec::FftSize() const {
    return round_to_power_of_two ? static_cast<int>(std::bit_ceil(static_cast<unsigned>(FrameLength()))) : FrameLength();
}
float KaldiFbankSpec::FMax() const { return f_max > 0.0f ? f_max : 0.5f * static_cast<float>(sample_rate) + f_max; }

std::string ValidateKaldiFbank(const KaldiFbankSpec& spec) {
    if (spec.sample_rate < 1) return "sample_rate must be at least 1 Hz (" + std::to_string(spec.sample_rate) + ")";
    const double length = SamplesIn(spec.sample_rate, spec.frame_length_ms);
    const double shift = SamplesIn(spec.sample_rate, spec.frame_shift_ms);
    if (!(length >= 2.0 && length <= kMaxFrame))
        return "frame_length_ms (" + std::to_string(spec.frame_length_ms) + ") must hold 2 .. " +
               std::to_string(kMaxFrame) + " samples at " + std::to_string(spec.sample_rate) + " Hz";
    if (!(shift >= 1.0 && shift <= kMaxFrame))
        return "frame_shift_ms (" + std::to_string(spec.frame_shift_ms) + ") must hold 1 .. " +
               std::to_string(kMaxFrame) + " samples at " + std::to_string(spec.sample_rate) + " Hz";
    if (spec.FftSize() % 2 != 0)
        return "a frame of " + std::to_string(spec.FrameLength()) +
               " samples is odd: turn round_to_power_of_two on, or choose a frame length with an even number of samples";
    if (static_cast<int>(spec.window) < 0 || static_cast<int>(spec.window) > static_cast<int>(KaldiWindow::Rectangular))
        return "unknown window type " + std::to_string(static_cast<int>(spec.window));
    if (!(spec.preemphasis >= 0.0f && spec.preemphasis <= 1.0f))
        return "preemphasis must be 0 .. 1 (" + std::to_string(spec.preemphasis) + ")";
    if (spec.n_mels < 4 || spec.n_mels > kMaxMels)
        return "n_mels must be 4 .. " + std::to_string(kMaxMels) + " (" + std::to_string(spec.n_mels) + ")";
    const float nyquist = 0.5f * static_cast<float>(spec.sample_rate);
    if (!(spec.f_min >= 0.0f && spec.f_min < nyquist))
        return "f_min must be 0 Hz or more and below half the sample rate (" + std::to_string(spec.f_min) + ")";
    if (!(spec.FMax() > spec.f_min && spec.FMax() <= nyquist))
        return "f_max (" + std::to_string(spec.FMax()) + " Hz) must be above f_min (" + std::to_string(spec.f_min) +
               " Hz) and at most half the sample rate (" + std::to_string(nyquist) + " Hz)";
    return {};
}

int64_t KaldiFrameCount(const KaldiFbankSpec& spec, int64_t samples) {
    if (samples < 1 || !ValidateKaldiFbank(spec).empty()) return 0;
    const int64_t length = spec.FrameLength(), shift = spec.FrameShift();
    if (spec.snip_edges) return samples < length ? 0 : 1 + (samples - length) / shift;
    return (samples + shift / 2) / shift;
}

af::array KaldiFbank(const af::array& waveforms, const KaldiFbankSpec& spec) {
    RequireValid(spec);
    const af::array clips = AsClips(waveforms);
    return EveryFrame(clips, af::constant(static_cast<int>(clips.dims(0)), 1, clips.dims(1), s32), spec);
}

af::array KaldiFbank(const af::array& waveforms, const af::array& lengths, const KaldiFbankSpec& spec) {
    RequireValid(spec);
    const af::array clips = AsClips(waveforms);
    const af::array own = detail::WithinRow(PerClip(lengths, clips.dims(1), "lengths", s32), 0, clips.dims(0));
    const int length = spec.FrameLength(), shift = spec.FrameShift();
    const af::array none = af::constant(0, own.dims(), s32);
    const af::array own_frames = spec.snip_edges ? af::select(own >= length, 1 + (own - length) / shift, none)
                                                 : af::array((own + shift / 2) / shift);
    const af::array features = EveryFrame(clips, own, spec);
    return af::select(detail::OwnFrameMask(own_frames, features.dims(0), features.dims(1)), features, 0.0);
}

af::array Preemphasis(const af::array& waveforms, float coefficient) {
    if (!std::isfinite(coefficient)) Refuse("the pre-emphasis coefficient must be a number");
    const af::array clips = AsClips(waveforms);
    const dim_t samples = clips.dims(0);
    if (samples == 1 || coefficient == 0.0f) return clips;
    return af::join(0, clips(Rows(0, 0), af::span),
                    clips(Rows(1, samples - 1), af::span) - coefficient * clips(Rows(0, samples - 2), af::span));
}

af::array Preemphasis(const af::array& waveforms, const af::array& lengths, float coefficient) {
    const af::array out = Preemphasis(waveforms, coefficient);
    return detail::KeepOwn(out, PerClip(lengths, out.dims(1), "lengths", s32));
}

}  // namespace cyxwiz::audio
