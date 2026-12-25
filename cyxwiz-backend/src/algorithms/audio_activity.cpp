// Which frames of a clip hold sound that stands out from its background, and
// clips without their silence, on the ArrayFire device (cyxwiz/audio_dsp.h).

#ifndef NOMINMAX
#define NOMINMAX
#endif

#include "cyxwiz/audio_dsp.h"

#include "audio_dsp_internal.h"

#include <arrayfire.h>

#include <algorithm>
#include <cmath>
#include <string>

namespace cyxwiz::audio {

using detail::AsClips;
using detail::PerClip;
using detail::Refuse;
using detail::RequireValid;

namespace {

constexpr int kBands = 40;
constexpr float kLowestHz = 80.0f;
constexpr float kHighestHz = 8000.0f;
constexpr double kSmoothMs = 20.0;    // a band is averaged over this much on each side
constexpr int kQuietShare = 10;       // the background: the quietest tenth of the frames
constexpr double kSmallest = 1e-30;   // against 0 / 0 in a clip of digital silence

af::seq Range(dim_t first, dim_t last) { return af::seq(static_cast<double>(first), static_cast<double>(last)); }

// The bands the decision is made in: the frames of `spec`, power, 40 mels.
AudioFeatureSpec BandSpec(const AudioFeatureSpec& spec) {
    AudioFeatureSpec bands = spec;
    bands.power = 2.0f;
    bands.scale = FeatureScale::Linear;
    bands.n_mels = kBands;
    bands.f_min = kLowestHz;
    bands.f_max = std::min(kHighestHz, static_cast<float>(spec.sample_rate / 2));
    bands.mel_scale = MelScale::Htk;
    bands.mel_norm = MelNorm::None;
    return bands;
}

// Whole frames in `ms`, to the nearest, at most `most`.
dim_t FramesIn(double ms, const AudioFeatureSpec& spec, dim_t most) {
    const double frames = std::floor(ms * 0.001 * spec.sample_rate / spec.HopLength() + 0.5);
    return static_cast<dim_t>(std::min(frames, static_cast<double>(most)));
}

// values (rows, frames, clips) with `n` frames of zeros before.
af::array ZerosBefore(const af::array& values, dim_t n) {
    return n == 0 ? values : af::join(1, af::constant(0.0f, values.dims(0), n, values.dims(2), f32), values);
}

// Frame t: the values' frame t + n, 0 past the last one.
af::array Later(const af::array& values, dim_t n) {
    const dim_t frames = values.dims(1);
    const af::array zeros = af::constant(0.0f, values.dims(0), std::min(n, frames), values.dims(2), f32);
    if (n >= frames) return zeros;
    return af::join(1, values(af::span, Range(n, frames - 1), af::span), zeros);
}

// Frame t: the sum of the frames t .. t + width - 1. Sums of 1, 2, 4, .. frames
// put together, about 2 log2(width) steps, and no running total whose rounding
// a loud frame would leave behind in the quiet ones after it.
af::array SumAhead(const af::array& values, dim_t width) {
    af::array sum = af::constant(0.0f, values.dims(), f32), block = values;
    dim_t held = 0;
    for (dim_t size = 1; size <= width; size *= 2) {
        if ((width & size) != 0) {
            sum = sum + (held == 0 ? block : Later(block, held));
            sum.eval();
            held += size;
        }
        if (size * 2 <= width) {
            block = block + Later(block, size);
            block.eval();
        }
    }
    return sum;
}

// Frame t: the sum of the frames t - width + 1 .. t.
af::array SumBehind(const af::array& values, dim_t width) {
    return SumAhead(ZerosBefore(values, width - 1), width)(af::span, Range(0, values.dims(1) - 1), af::span);
}

// Frame t: the sum of the frames t - reach .. t + reach.
af::array SumAround(const af::array& values, dim_t reach) {
    return SumAhead(ZerosBefore(values, reach), 2 * reach + 1)(af::span, Range(0, values.dims(1) - 1), af::span);
}

// How far each frame stands out: (1, frames, clips), 0 for the background and
// after a clip's own frames. `own_frames` (1, clips) s32.
af::array Score(const af::array& power, const af::array& own_frames, const AudioFeatureSpec& bands, float range_db) {
    const dim_t frames = power.dims(1), clips = power.dims(2);
    const auto down = [](const af::array& row) { return af::tile(row, static_cast<unsigned>(kBands)); };
    const auto along = [frames](const af::array& column) { return af::tile(column, 1, static_cast<unsigned>(frames)); };

    // Each band averaged over the clip's own frames around.
    const dim_t reach = std::max<dim_t>(1, FramesIn(kSmoothMs, bands, frames));
    const af::array own = detail::OwnFrameMask(own_frames, 1, frames);
    const af::array around = af::max(SumAround(own.as(f32), reach), 1.0);  // the own frames in reach
    const af::array smooth =
        af::select(down(own), SumAround(af::select(down(own), power, 0.0), reach) / down(around), 0.0);
    smooth.eval();

    // A band whose filter is all zero says nothing.
    const af::array used = af::moddims(af::max(MelFilterbank(bands), 0) > 0.0f, kBands, 1, 1).as(f32);
    const af::array weights =
        af::tile(used / down(af::sum(used, 0)), 1, static_cast<unsigned>(frames), static_cast<unsigned>(clips));
    const af::array level = af::sum(smooth * weights, 0);  // (1, frames, clips)

    // The background: each band's mean over the clip's quietest tenth of
    // frames (every frame up to the level of the last of them).
    const af::array levels = af::moddims(level, frames, clips);
    const af::array own_column = af::moddims(own, frames, clips);
    const af::array sorted = af::sort(af::select(own_column, levels, af::constant(af::Inf, frames, clips, f32)), 0);
    const af::array count = af::max((own_frames + (kQuietShare - 1)) / kQuietShare, af::constant(1, 1, clips, s32));
    const af::array last = count - 1 + af::range(af::dim4(1, clips), 1, s32) * static_cast<int>(frames);
    const af::array limit = af::moddims(af::lookup(af::flat(sorted), af::flat(last)), 1, clips);
    const af::array quiet =
        af::moddims(own_column && levels <= af::tile(limit, static_cast<unsigned>(frames)), 1, frames, clips).as(f32);
    const af::array held = af::max(af::sum(quiet, 1), 1.0);
    af::array background = af::sum(smooth * down(quiet), 1) / down(held);  // (bands, 1, clips)
    const af::array floor = af::max(level, 1) * static_cast<float>(std::pow(10.0, -range_db / 10.0));
    background = af::max(af::max(background, down(floor)), kSmallest);

    const af::array ratio = af::max(smooth / along(background), 1.0);
    return af::sum((ratio - 1.0f - af::log(ratio)) * weights, 0);
}

}  // namespace

std::string ValidateVoiceActivity(const VoiceActivitySpec& activity, const AudioFeatureSpec& spec) {
    const std::string error = ValidateSpec(spec);
    if (!error.empty()) return error;
    const auto within = [](float v, float low, float high) { return v >= low && v <= high; };
    if (!(std::isfinite(activity.threshold) && activity.threshold > 0.0f))
        return "the activity threshold must be above 0 (" + std::to_string(activity.threshold) + ")";
    if (!within(activity.range_db, 1.0f, 120.0f))
        return "the activity range must be 1 .. 120 dB (" + std::to_string(activity.range_db) + ")";
    if (!within(activity.shortest_ms, 0.0f, 60000.0f))
        return "the shortest activity must be 0 .. 60000 ms (" + std::to_string(activity.shortest_ms) + ")";
    if (!within(activity.hold_ms, 0.0f, 60000.0f))
        return "the hold must be 0 .. 60000 ms (" + std::to_string(activity.hold_ms) + ")";
    if (static_cast<float>(spec.sample_rate / 2) <= kLowestHz)
        return "voice activity looks at frequencies from 80 Hz up; a sample rate of " +
               std::to_string(spec.sample_rate) + " Hz holds none";
    if (EmptyMelBands(BandSpec(spec)) == kBands)
        return "n_fft " + std::to_string(spec.n_fft) + " at " + std::to_string(spec.sample_rate) +
               " Hz is too short to tell frequencies apart; use a larger one";
    return {};
}

af::array VoiceActivity(const af::array& waveforms, const af::array& lengths, const AudioFeatureSpec& spec,
                        const VoiceActivitySpec& activity) {
    const std::string error = ValidateVoiceActivity(activity, spec);
    if (!error.empty()) Refuse(error);
    const af::array clips = AsClips(waveforms);
    const dim_t samples = clips.dims(0), count = clips.dims(1);
    const af::array own = detail::WithinRow(PerClip(lengths, count, "lengths", s32), 0, samples);
    const dim_t frames = detail::FramesOf(spec, samples);
    const dim_t n_fft = spec.n_fft, hop = spec.HopLength();

    // The clip mirrored at its own ends, whatever pad_mode says: frames half
    // full of zeros would pass for the quietest ones.
    const af::array signals =
        spec.center ? detail::MirrorOwn(clips, own, n_fft / 2, (frames - 1) * hop + n_fft, false) : clips;
    const AudioFeatureSpec bands = BandSpec(spec);
    const af::array power = detail::InFrameBlocks(signals, frames, n_fft, hop, [&](const af::array& framed) -> af::array {
        const af::array spectrum = DeviceRfft(framed * af::tile(FftWindow(spec), 1, static_cast<unsigned>(framed.dims(1)),
                                                                static_cast<unsigned>(framed.dims(2))));
        const af::array re = af::real(spectrum), im = af::imag(spectrum);
        return MelScaleSpectrogram(re * re + im * im, bands);
    });

    const af::array own_frames = detail::OwnFrames(own, spec);
    const af::array mask = detail::OwnFrameMask(own_frames, 1, frames);
    af::array marks = (Score(power, own_frames, bands, activity.range_db) > activity.threshold && mask).as(f32);
    marks.eval();
    // Only runs of `shortest` frames or more stay: a frame stays when a whole
    // run that holds it starts at it or up to shortest - 1 frames before.
    const dim_t shortest = FramesIn(activity.shortest_ms, spec, frames + 1);
    if (shortest > 1) {
        const af::array starts = (SumAhead(marks, shortest) > static_cast<float>(shortest) - 0.5f).as(f32);
        marks = (SumBehind(starts, shortest) > 0.5f).as(f32);
    }
    const dim_t hold = FramesIn(activity.hold_ms, spec, frames);
    if (hold > 0) marks = (SumAround(marks, hold) > 0.5f && mask).as(f32);
    marks.eval();
    return marks;
}

af::array TrimSilence(const af::array& waveforms, const af::array& lengths, const af::array& activity,
                      const AudioFeatureSpec& spec, SilenceTrim trim, af::array& kept) {
    RequireValid(spec);
    if (trim != SilenceTrim::Ends && trim != SilenceTrim::All)
        Refuse("unknown way to trim silence " + std::to_string(static_cast<int>(trim)));
    const af::array clips = AsClips(waveforms);
    const dim_t samples = clips.dims(0), count = clips.dims(1);
    detail::RequireIndexable(clips.elements() + 1, "a waveform batch");
    const af::array own = detail::WithinRow(PerClip(lengths, count, "lengths", s32), 0, samples);
    const dim_t frames = detail::FramesOf(spec, samples);
    if (activity.dims() != af::dim4(1, frames, count) || activity.iscomplex())
        Refuse("the activity must be (1, " + std::to_string(frames) + ", " + std::to_string(count) +
               "), a mark for each frame of these clips, not " + std::to_string(activity.dims(0)) + " x " +
               std::to_string(activity.dims(1)) + " x " + std::to_string(activity.dims(2)));

    // The frames kept, (frames, clips); with Ends all from the first active
    // one to the last.
    const af::array own_frames = detail::OwnFrames(own, spec);
    const af::dim4 grid(frames, count);
    const af::array frame = af::range(grid, 0, s32);
    af::array active = af::moddims(activity, grid) > 0 && af::moddims(detail::OwnFrameMask(own_frames, 1, frames), grid);
    if (trim == SilenceTrim::Ends) {
        const auto across = [frames](const af::array& row) { return af::tile(row, static_cast<unsigned>(frames)); };
        const af::array first = af::min(af::select(active, frame, af::constant(static_cast<int>(frames), grid, s32)), 0);
        const af::array last = af::max(af::select(active, frame, af::constant(-1, grid, s32)), 0);
        active = frame >= across(first) && frame <= across(last);
    }
    const af::array marks = af::flat(active.as(s32));
    marks.eval();

    // Every kept sample moves to its clip's next free place. The samples that
    // go all land in one place more, after the last clip, as zeros.
    const int hop = spec.HopLength(), spare = static_cast<int>(samples * count);
    // A sample belongs to the frame whose centre is nearest.
    const int from_centre = hop / 2 - (spec.center ? 0 : spec.n_fft / 2);
    af::array moved = af::constant(0.0f, samples * count + 1, f32);
    af::array taken = af::constant(0, 1, count, s32);  // the samples each clip has so far
    const af::array last_frame = detail::WithinRow(own_frames - 1, 0, frames - 1);
    const dim_t run = detail::RunSamples(samples, count);
    for (dim_t first = 0; first < samples; first += run) {
        const dim_t n = std::min(run, samples - first);
        const af::dim4 shape(n, count);
        const auto across = [n](const af::array& row) { return af::tile(row, static_cast<unsigned>(n)); };
        const af::array at = af::range(shape, 0, s32) + static_cast<int>(first);
        const af::array column = af::range(shape, 1, s32);
        const af::array nearest =
            af::min(af::max(at + from_centre, af::constant(0, shape, s32)) / hop, across(last_frame));
        const af::array keep =
            af::moddims(af::lookup(marks, af::flat(nearest + column * static_cast<int>(frames))), shape) > 0 &&
            at < across(own);
        const af::array ones = keep.as(s32);
        const af::array place = across(taken) + af::accum(ones, 0) - 1 + column * static_cast<int>(samples);
        const af::array slots = af::flat(af::select(keep, place, af::constant(spare, shape, s32)));
        slots.eval();
        const af::array part = clips(Range(first, first + n - 1), af::span);
        moved(slots) = af::flat(af::select(keep, part, 0.0));
        moved.eval();
        taken = taken + af::sum(ones, 0);
        taken.eval();
    }
    kept = af::flat(taken);
    af::array out = af::moddims(moved(Range(0, samples * count - 1)), samples, count);
    out.eval();
    return out;
}

}  // namespace cyxwiz::audio
