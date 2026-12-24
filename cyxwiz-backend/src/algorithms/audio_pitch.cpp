// The pitch of speech, one value per frame of a mel spectrogram (TOFIX251
// 251.20b): YIN (de Cheveigne and Kawahara, 2002) on ArrayFire, every frame of
// every clip one column. For a frame x, lag t and window W:
//
//   d(t)  = sum over j < W of (x[j] - x[j + t])^2 = E(0) + E(t) - 2 r(t)
//   d'(t) = d(t) t / (d(1) + ... + d(t)), 1 where that sum is 0
//
// r is the correlation of the first W samples with the whole frame (one FFT
// pair), E(t) the energy of the W samples from t on (a running sum). The first
// local minimum of d' whose parabola's depth is under the threshold gives the
// period, at the parabola's lowest point through d (the paper's step 5: d'
// leans towards short lags, which costs about 1 % at a period of 5 samples).

#ifndef NOMINMAX
#define NOMINMAX
#endif

#include "cyxwiz/audio_dsp.h"

#include "arrayfire_eval.h"
#include "audio_dsp_internal.h"
#include "device_fft.h"

#include <arrayfire.h>

#include <algorithm>
#include <cmath>
#include <string>

namespace cyxwiz::audio {

using detail::AsClips;
using detail::FrameClips;
using detail::Refuse;
using detail::RequireValid;

namespace {

// A frame more than 50 dB under its clip's loudest one is silent (a ratio of
// energies).
constexpr double kSilence = 1e-5;
// float32's FFT leaves about 1e-7 of a frame's energy as noise in d. Where the
// mean of d(1) .. d(t) is under this share of the energy, the frame is
// constant as far as float32 can tell: d' is 1, as for a sum of 0.
constexpr float kConstant = 1e-6f;
constexpr double kNoPeriod = 1e30;
constexpr dim_t kBlockValues = dim_t{1} << 21;  // samples of the frames measured at once

// Lags and frame sizes in samples.
struct PitchFrame {
    dim_t shortest, longest;  // the lags searched
    dim_t window;             // W, two longest periods
    dim_t length;             // window + the longest lag + the neighbour its parabola reads
    dim_t lead;               // from the frame's start to the sample it measures
    dim_t fft;
};

PitchFrame FrameOf(const PitchSpec& pitch, int sample_rate) {
    PitchFrame f{};
    f.shortest = std::max<dim_t>(2, static_cast<dim_t>(std::floor(sample_rate / static_cast<double>(pitch.f_max))));
    f.longest = static_cast<dim_t>(std::ceil(sample_rate / static_cast<double>(pitch.f_min)));
    f.window = 2 * f.longest;
    f.length = f.window + f.longest + 1;
    // The pairs of lag t lie around start + (W + t) / 2: the middle of the lag
    // range is put on the sample measured.
    f.lead = (2 * f.window + f.shortest + f.longest) / 4;
    f.fft = 1;
    while (f.fft < f.length) f.fft *= 2;
    return f;
}

// Samples from .. from + count - 1 of every clip, 0 outside the clip.
af::array SamplesOrZeros(const af::array& clips, dim_t from, dim_t count) {
    const dim_t first = std::clamp<dim_t>(from, 0, clips.dims(0));
    const dim_t end = std::clamp<dim_t>(from + count, first, clips.dims(0));
    if (first == end) return af::constant(0.0f, count, clips.dims(1), f32);
    af::array out = clips(af::seq(static_cast<double>(first), static_cast<double>(end - 1)), af::span);
    const dim_t before = first - from, after = count - before - (end - first);
    if (before > 0) out = af::join(0, af::constant(0.0f, before, clips.dims(1), f32), out);
    if (after > 0) out = af::join(0, out, af::constant(0.0f, after, clips.dims(1), f32));
    return out;
}

af::array ZerosBelow(const af::array& columns, dim_t rows) {
    if (columns.dims(0) == rows) return columns;
    return af::join(0, columns, af::constant(0.0f, rows - columns.dims(0), columns.dims(1), f32));
}

// The pitch in Hz (0: no minimum under the threshold) and the energy of each
// frame, a column of `frames`: both (1, columns).
void MeasureFrames(const af::array& frames, const PitchFrame& f, const PitchSpec& pitch, int sample_rate,
                   af::array& hz, af::array& energy) {
    const dim_t columns = frames.dims(1);
    const auto rows = [](const af::array& a, dim_t first, dim_t last) -> af::array {
        return a(af::seq(static_cast<double>(first), static_cast<double>(last)), af::span);
    };
    const auto down = [](const af::array& row, dim_t count) -> af::array {
        return af::tile(row, static_cast<unsigned>(count));
    };

    // A constant added to a frame changes no difference; without it the
    // energies hold only what moves.
    af::array x = frames - down(af::mean(frames, 0), f.length);
    x.eval();
    const af::array running = af::accum(x * x, 0);
    const dim_t lags = f.longest + 2;  // 0 .. longest + 1
    const af::array window_energy =
        rows(running, f.window - 1, f.window + lags - 2) -
        af::join(0, af::constant(0.0f, 1, columns, f32), rows(running, 0, lags - 2));
    energy = rows(running, f.length - 1, f.length - 1);

    const af::array spectra = af::conjg(DeviceRfft(ZerosBelow(rows(x, 0, f.window - 1), f.fft))) *
                              DeviceRfft(ZerosBelow(x, f.fft));
    const af::array correlation = rows(DeviceIrfft(spectra, f.fft), 0, lags - 1);

    const af::array lag = af::range(af::dim4(lags, columns), 0, f32);
    af::array d = af::max(down(rows(window_energy, 0, 0), lags) + window_energy - 2.0f * correlation, 0.0);
    d = af::select(lag > 0.0f, d, 0.0);
    d.eval();
    const af::array sum = af::accum(d, 0);
    af::array normalized = af::select(sum <= kConstant * down(energy, lags) * lag, 1.0, d * lag / sum);
    normalized.eval();

    // Each lag searched, with its two neighbours.
    const auto at = [&](const af::array& a, dim_t shift) { return rows(a, f.shortest + shift, f.longest + shift); };
    const af::array left = at(normalized, -1), here = at(normalized, 0), right = at(normalized, 1);
    const af::array minimum = here < left && here <= right;
    const af::array bend = af::select(minimum, left - 2.0f * here + right, 1.0);
    const af::array depth = here - 0.125f * (left - right) * (left - right) / bend;

    const af::array d_left = at(d, -1), d_right = at(d, 1);
    const af::array d_bend = d_left - 2.0f * at(d, 0) + d_right;
    const af::array shift = af::select(
        d_bend > 0.0f, af::clamp(0.5f * (d_left - d_right) / af::select(d_bend > 0.0f, d_bend, 1.0), -1.0, 1.0), 0.0);

    // Two minima are at least two lags apart, so the first one has the
    // smallest refined lag.
    const af::array period =
        af::min(af::select(minimum && depth < pitch.threshold, at(lag, 0) + shift, kNoPeriod), 0);
    hz = af::select(period < 0.5 * kNoPeriod, static_cast<float>(sample_rate) / period, 0.0);
    // A frame that holds a value that is not finite has no pitch, and is not
    // its clip's loudest.
    energy = af::select(af::isNaN(energy) || af::isInf(energy), 0.0, energy);
    EvalArrays(hz, energy);
}

}  // namespace

std::string ValidatePitch(const PitchSpec& pitch, int sample_rate) {
    if (pitch.pitch_version != kPitchVersion)
        return "the pitch settings were made for version " + std::to_string(pitch.pitch_version) +
               "; this build measures version " + std::to_string(kPitchVersion);
    if (sample_rate < 1) return "sample_rate must be at least 1 Hz (" + std::to_string(sample_rate) + ")";
    if (!(std::isfinite(pitch.f_min) && pitch.f_min >= 1.0f))
        return "the lowest pitch must be at least 1 Hz (" + std::to_string(pitch.f_min) + ")";
    if (!(std::isfinite(pitch.f_max) && pitch.f_max > pitch.f_min))
        return "the highest pitch (" + std::to_string(pitch.f_max) + " Hz) must be above the lowest (" +
               std::to_string(pitch.f_min) + " Hz)";
    if (static_cast<double>(pitch.f_max) > sample_rate / 4.0)
        return "the highest pitch (" + std::to_string(pitch.f_max) + " Hz) must be at most a quarter of the sample rate (" +
               std::to_string(sample_rate) + " Hz)";
    if (!(pitch.threshold > 0.0f && pitch.threshold < 1.0f))
        return "the voicing threshold must be between 0 and 1 (" + std::to_string(pitch.threshold) + ")";
    return {};
}

af::array MeasurePitch(const af::array& waveforms, const AudioFeatureSpec& mel, const PitchSpec& pitch) {
    const af::array clips = AsClips(waveforms);
    return MeasurePitch(clips, af::constant(static_cast<int>(clips.dims(0)), clips.dims(1), s32), mel, pitch);
}

af::array MeasurePitch(const af::array& waveforms, const af::array& lengths, const AudioFeatureSpec& mel,
                       const PitchSpec& pitch) {
    RequireValid(mel);
    const std::string error = ValidatePitch(pitch, mel.sample_rate);
    if (!error.empty()) Refuse(error);
    af::array clips = AsClips(waveforms);
    const dim_t samples = clips.dims(0), count = clips.dims(1);
    if (lengths.elements() != count || lengths.iscomplex())
        Refuse("the lengths must be one number per clip (" + std::to_string(count) + " clips, " +
               std::to_string(lengths.elements()) + " lengths)");
    const int64_t frames = FrameCount(mel, samples);
    if (frames < 1)
        Refuse("a clip of " + std::to_string(samples) + " samples is too short for a frame of the mel spectrogram (n_fft " +
               std::to_string(mel.n_fft) + ")");

    const af::array own = af::clamp(af::flat(lengths).as(s32), 0.0, static_cast<double>(samples)).as(s32);
    const af::array sample = af::range(af::dim4(samples, count), 0, s32);
    clips = af::select(sample < af::tile(af::moddims(own, 1, count), static_cast<unsigned>(samples)), clips, 0.0);
    clips.eval();

    const PitchFrame f = FrameOf(pitch, mel.sample_rate);
    const dim_t hop = mel.HopLength();
    const dim_t start = (mel.center ? 0 : mel.n_fft / 2) - f.lead;
    const dim_t block = std::max<dim_t>(1, kBlockValues / (f.fft * count));
    af::array hz, energy;
    for (dim_t first = 0; first < frames; first += block) {
        const dim_t made = std::min<dim_t>(block, frames - first);
        const af::array span = SamplesOrZeros(clips, start + first * hop, (made - 1) * hop + f.length);
        const af::array framed = af::moddims(FrameClips(span, made, f.length, hop), f.length, made * count);
        af::array block_hz, block_energy;
        MeasureFrames(framed, f, pitch, mel.sample_rate, block_hz, block_energy);
        block_hz = af::moddims(block_hz, 1, made, count);
        block_energy = af::moddims(block_energy, 1, made, count);
        hz = first == 0 ? block_hz : af::join(1, hz, block_hz);
        energy = first == 0 ? block_energy : af::join(1, energy, block_energy);
    }

    // Each clip's own frames, FrameCount of its own length: frame j is there
    // when j hop <= length + 2 pad - n_fft, and with reflect padding only for a
    // clip longer than the pad.
    const int pad = mel.center ? mel.n_fft / 2 : 0;
    const int least = mel.center && mel.pad_mode == PadMode::Reflect ? pad : 0;
    const af::array each = af::tile(af::moddims(own, 1, 1, count), 1, static_cast<unsigned>(frames));
    const af::array frame = af::range(af::dim4(1, frames, count), 1, s32);
    const af::array real = frame * static_cast<int>(hop) <= each + (2 * pad - mel.n_fft) && each > least;
    energy = af::select(real, energy, 0.0);
    const af::array loudest = af::tile(af::max(energy, 1), 1, static_cast<unsigned>(frames));
    hz = af::select(energy > 0.0f && energy >= static_cast<float>(kSilence) * loudest, hz, 0.0);
    hz.eval();
    return hz;
}

}  // namespace cyxwiz::audio
