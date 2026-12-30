// The pitch of speech, one value per frame of a mel spectrogram (TOFIX251
// 251.20b): YIN (de Cheveigne and Kawahara, 2002) on ArrayFire, every frame of
// every clip one column. For a frame x, lag t and window W:
//
//   d(t)  = sum over j < W of (x[j] - x[j + t])^2 = E(0) + E(t) - 2 r(t)
//   d'(t) = d(t) t / (d(1) + ... + d(t)), 1 where that sum is 0
//
// r is the correlation of the first W samples with the whole frame (one FFT
// pair), E(t) the energy of the W samples from t on (a running sum). A local
// minimum of d' is a possible period: its depth is read off a parabola through
// d', its place off one through d (the paper's step 5: d' leans towards short
// lags, which costs about 1 % at a period of 5 samples).
//
// Which one is the period, a frame cannot always tell on its own: in speech the
// third or the half of it can repeat nearly as well. So in place of the paper's
// first minimum under a threshold, one path of least cost runs over the clip,
// through each frame's cheapest minima or an unvoiced state (Boersma, 1993).

#ifndef NOMINMAX
#define NOMINMAX
#endif

#include "cyxwiz/audio_dsp.h"

#include "arrayfire_eval.h"
#include "arrayfire_launch_limits.h"
#include "audio_dsp_internal.h"
#include "device_fft.h"

#include <arrayfire.h>

#include <algorithm>
#include <cmath>
#include <string>
#include <utility>
#include <vector>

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

// The path. The costs were chosen on two speakers of the spoken digits against
// librosa's pYIN and checked on two others (test_oracle_audio_pitch_digits).
constexpr int kCandidates = 4;             // minima kept per frame; 3 to 8 did equally well
constexpr int kStates = kCandidates + 1;   // 0 is unvoiced, then the minima from the cheapest
constexpr double kNoMinimum = 1e6;         // the cost of a minimum a frame does not have
// Depths under this count as equally deep: between two samples a true period
// reads up to 0.12 at 8 kHz (5 samples long), its double less.
constexpr double kDeep = 0.15;
// Of equally deep minima the shortest lag is the period: every multiple of a
// period repeats as well. More than this pulls speech to a third of its period.
constexpr double kPerOctave = 0.02;
constexpr double kJump = 0.35;             // a change of the pitch by an octave
constexpr double kVoicingChange = 0.15;    // from voiced to unvoiced or back
// The time between frames the two changes are priced for. They are scaled to the
// clip's own, so the path does not depend on the hop.
constexpr double kFrameSeconds = 0.016;
// Backtracking reads one packed decision per frame. The forward recurrence
// has up to 13 buffers per frame and needs the active device's budget.
constexpr dim_t kBackFrames = 4;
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

// Each frame's (a column of `frames`) cheapest minima, their cost (kNoMinimum:
// none) and period in samples, both (kCandidates, columns), and its energy
// (1, columns).
void MeasureFrames(const af::array& frames, const PitchFrame& f, af::array& costs, af::array& periods,
                   af::array& energy) {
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

    af::array period = af::flat(at(lag, 0) + shift);
    period.eval();
    af::array cost = af::select(
        minimum, af::max(depth, kDeep) + kPerOctave * af::log2(at(lag, 0) / static_cast<float>(f.shortest)), kNoMinimum);
    cost.eval();
    const dim_t searched = cost.dims(0);
    const af::array row = af::range(cost.dims(), 0, u32);
    const af::array column_start = af::range(af::dim4(columns), 0, u32) * static_cast<unsigned>(searched);
    for (int c = 0; c < kCandidates; ++c) {
        af::array least, index;
        af::min(least, index, cost, 0);
        const af::array found = af::moddims(af::lookup(period, af::flat(index).as(u32) + column_start), 1, columns);
        costs = c == 0 ? least : af::join(0, costs, least);
        periods = c == 0 ? found : af::join(0, periods, found);
        cost = af::select(row == down(index.as(u32), searched), kNoMinimum, cost);
        cost.eval();
    }
    // A frame that holds a value that is not finite has no pitch, and is not
    // its clip's loudest.
    energy = af::select(af::isNaN(energy) || af::isInf(energy), 0.0, energy);
    energy.eval();
    EvalArrays(costs, periods);
}

// Digit `place` of `word`, whole numbers in base kStates below 2^24. The halves
// keep a quotient off the whole number it could be rounded under.
af::array Digit(const af::array& word, const af::array& place) {
    af::array power = af::constant(1.0f, place.dims(), f32);
    double value = 1.0;
    for (int p = 1; p < kStates; ++p) {
        value *= kStates;
        power = af::select(place > p - 0.5, value, power);
    }
    const af::array shifted = af::floor((word + 0.5f) / power);
    return shifted - static_cast<float>(kStates) * af::floor((shifted + 0.5f) / static_cast<float>(kStates));
}

// The path of least cost over each clip's own frames, by the recurrence
//
//   Q(0, s) = cost(0, s),  Q(j, s) = cost(j, s) + min over r of (Q(j-1, r) + change(r, s))
//
// Returns the state of each frame, (clips, frames) float32. Of equal sums the
// lower state wins. `cost` is (clips, frames, kCandidates), `place` the periods
// as a cost, so that a change costs their distance; an unvoiced frame costs
// `unvoiced`, a change of voicing `voicing`. Past a clip's end (`own` frames)
// the sums stand still and each state comes from itself, so the way back starts
// at the clip's own last frame.
//
// Every array of a step is one value per clip, so several frames are one
// element-wise kernel. A frame's decisions, the state each state came from, are
// one float32 word in base kStates.
af::array BestPath(const af::array& cost, const af::array& place, const af::array& own, double unvoiced,
                   double voicing) {
    const dim_t clips = cost.dims(0), frames = cost.dims(1);
    const auto one = [](const af::array& a, dim_t frame, int candidate) -> af::array {
        return a(af::span, static_cast<int>(frame), candidate);
    };
    const auto places = [&](dim_t frame) {
        std::vector<af::array> at(kStates);
        for (int s = 1; s < kStates; ++s) at[s] = one(place, frame, s - 1);
        return at;
    };

    std::vector<af::array> sums(kStates);
    sums[0] = af::constant(unvoiced, clips, f32);
    for (int s = 1; s < kStates; ++s) sums[s] = one(cost, 0, s - 1);
    std::vector<af::array> before = places(0);
    std::vector<af::array> decisions(static_cast<size_t>(frames));  // of frame 0: none
    const auto bytes = cyxwiz::detail::SelectedKernelParameterBytes();
    const dim_t forward_frames = static_cast<dim_t>(cyxwiz::detail::PitchFramesPerEvaluation(bytes));
    const bool small_kernel = bytes != 0 && bytes < 2048;
    for (dim_t first = 1; first < frames; first += forward_frames) {
        const dim_t end = std::min(frames, first + forward_frames);
        for (dim_t j = first; j < end; ++j) {
            std::vector<af::array> now = places(j), next(kStates);
            const af::array real = own > static_cast<double>(j);
            af::array word = af::constant(0.0f, clips, f32), least;
            double digit = 1.0;
            for (int s = 0; s < kStates; ++s) {
                af::array best = s == 0 ? sums[0] : sums[0] + voicing;
                af::array origin = af::constant(0.0f, clips, f32);
                for (int r = 1; r < kStates; ++r) {
                    const af::array through = s == 0 ? sums[r] + voicing : sums[r] + af::abs(now[s] - before[r]);
                    const af::array better = through < best;
                    origin = af::select(better, static_cast<double>(r), origin);
                    best = af::select(better, through, best);
                }
                next[s] = s == 0 ? best + unvoiced : best + one(cost, j, s - 1);
                // Even one frame combines all predecessor states. On small
                // kernels finish each candidate before comparing candidates.
                if (small_kernel) EvalArrays(next[s], origin);
                least = s == 0 ? next[s] : af::min(least, next[s]);
                word = word + af::select(real, origin, static_cast<double>(s)) * digit;
                digit *= kStates;
            }
            // Counted from the least one, so a long clip keeps float32's digits.
            for (int s = 0; s < kStates; ++s) sums[s] = af::select(real, next[s] - least, sums[s]);
            before = std::move(now);
            decisions[static_cast<size_t>(j)] = word;
        }
        std::vector<af::array*> made;
        for (af::array& sum : sums) made.push_back(&sum);
        for (dim_t j = first; j < end; ++j) made.push_back(&decisions[static_cast<size_t>(j)]);
        EvalArrayList(made, small_kernel ? ArrayEvalMode::Independent : ArrayEvalMode::SharedInputs);
    }

    af::array state = af::constant(0.0f, clips, f32), least = sums[0];
    for (int s = 1; s < kStates; ++s) {
        const af::array better = sums[s] < least;
        state = af::select(better, static_cast<double>(s), state);
        least = af::select(better, sums[s], least);
    }
    state.eval();
    // The way back, kBackFrames states to a word.
    const dim_t chunks = (frames + kBackFrames - 1) / kBackFrames;
    af::array words = af::constant(0.0f, clips, chunks, f32);
    words.eval();
    for (dim_t chunk = chunks; chunk-- > 0;) {
        const dim_t first = chunk * kBackFrames;
        af::array word = af::constant(0.0f, clips, f32);
        for (dim_t j = std::min(frames, first + kBackFrames); j-- > first;) {
            word = word + state * std::pow(static_cast<double>(kStates), static_cast<double>(j - first));
            if (j > 0) state = Digit(decisions[static_cast<size_t>(j)], state);
        }
        EvalArrays(word, state);
        words(af::span, static_cast<int>(chunk)) = word;
    }
    const af::array each = af::moddims(
        af::tile(af::moddims(words, clips, 1, chunks), 1, static_cast<unsigned>(kBackFrames)), clips, kBackFrames * chunks);
    const af::array place_in_word =
        af::moddims(af::range(af::dim4(clips, kBackFrames, chunks), 1, f32), clips, kBackFrames * chunks);
    return Digit(each, place_in_word)(af::span, af::seq(0, static_cast<double>(frames - 1)));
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
    af::array costs, periods, energy;
    for (dim_t first = 0; first < frames; first += block) {
        const dim_t made = std::min<dim_t>(block, frames - first);
        const af::array span = SamplesOrZeros(clips, start + first * hop, (made - 1) * hop + f.length);
        const af::array framed = af::moddims(FrameClips(span, made, f.length, hop), f.length, made * count);
        af::array block_costs, block_periods, block_energy;
        MeasureFrames(framed, f, block_costs, block_periods, block_energy);
        block_costs = af::moddims(block_costs, kCandidates, made, count);
        block_periods = af::moddims(block_periods, kCandidates, made, count);
        block_energy = af::moddims(block_energy, 1, made, count);
        costs = first == 0 ? block_costs : af::join(1, costs, block_costs);
        periods = first == 0 ? block_periods : af::join(1, periods, block_periods);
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
    const af::array heard = energy > 0.0f && energy >= static_cast<float>(kSilence) * loudest;

    // One value per clip and frame first: the path runs over (clips, frames, candidates).
    af::array cost = af::reorder(af::select(af::tile(heard, kCandidates), costs, kNoMinimum), 2, 1, 0);
    cost.eval();
    af::array period = af::reorder(periods, 2, 1, 0);
    period.eval();
    const double step = kFrameSeconds * mel.sample_rate / static_cast<double>(hop);
    af::array place = af::log2(period) * (kJump * step);
    place.eval();
    af::array own_frames = af::flat(af::sum(real.as(f32), 1));
    own_frames.eval();
    const af::array state = BestPath(cost, place, own_frames, pitch.threshold, kVoicingChange * step);

    af::array hz = af::constant(0.0f, count, frames, f32);
    for (int c = 0; c < kCandidates; ++c)
        hz = af::select(state == static_cast<double>(c + 1),
                        static_cast<float>(mel.sample_rate) / period(af::span, af::span, c), hz);
    // Past a clip's end the path stands still in its last state.
    hz = af::select(real, af::moddims(af::transpose(hz), 1, frames, count), 0.0);
    hz.eval();
    return hz;
}

}  // namespace cyxwiz::audio
