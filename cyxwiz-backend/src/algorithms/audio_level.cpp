// Recordings brought to one level, on the ArrayFire device
// (cyxwiz/audio_dsp.h: EvenLevel).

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

using detail::PerClip;
using detail::Refuse;

namespace {

// Squares are added in groups of this many and the groups' sums after that: a
// float32 running total over minutes of samples would lose the quiet ones.
constexpr dim_t kGroup = 1024;

af::array SumInGroups(const af::array& squares) {
    const dim_t rows = squares.dims(0), clips = squares.dims(1), over = rows % kGroup;
    if (rows < 2 * kGroup) return af::sum(squares, 0);
    const af::array whole = over == 0 ? squares : squares(af::seq(0, static_cast<double>(rows - over - 1)), af::span);
    af::array sum = af::moddims(af::sum(af::sum(af::moddims(whole, kGroup, rows / kGroup, clips), 0), 1), 1, clips);
    if (over != 0) sum = sum + af::sum(squares(af::seq(static_cast<double>(rows - over), af::end), af::span), 0);
    return sum;
}

float Amplitude(float db) { return std::pow(10.0f, db / 20.0f); }

}  // namespace

std::string ValidateLevel(const LevelSpec& level) {
    const auto within = [](float v, float low, float high) { return v >= low && v <= high; };
    if (!within(level.target_db, -60.0f, 0.0f))
        return "the level must be -60 .. 0 dB (" + std::to_string(level.target_db) + ")";
    if (!within(level.peak_db, -60.0f, 0.0f))
        return "the peak limit must be -60 .. 0 dB (" + std::to_string(level.peak_db) + ")";
    if (level.peak_db < level.target_db)
        return "the peak limit must not be below the level: no sound has a peak softer than its level";
    if (!within(level.most_gain_db, 0.0f, 120.0f))
        return "the most a recording is raised must be 0 .. 120 dB (" + std::to_string(level.most_gain_db) + ")";
    return {};
}

af::array EvenLevel(const af::array& waveforms, const af::array& lengths, const LevelSpec& level, af::array* gains) {
    if (const std::string error = ValidateLevel(level); !error.empty()) Refuse(error);
    const af::array given = detail::AsClips(waveforms);
    const dim_t samples = given.dims(0), count = given.dims(1);
    const af::array own = detail::WithinRow(PerClip(lengths, count, "lengths", s32), 0, samples);
    af::array clips = detail::KeepOwn(given, own);
    clips.eval();

    af::array energy = af::constant(0.0f, 1, count, f32), highest = af::constant(0.0f, 1, count, f32);
    const dim_t run = detail::RunSamples(samples, count);
    for (dim_t first = 0; first < samples; first += run) {
        const dim_t last = std::min(samples, first + run) - 1;
        const af::array part = clips(af::seq(static_cast<double>(first), static_cast<double>(last)), af::span);
        const af::array squares = part * part;
        squares.eval();
        energy = energy + SumInGroups(squares);
        highest = af::max(highest, af::max(squares, 0));
        energy.eval();
        highest.eval();
    }
    const af::array peak = af::sqrt(highest);

    // A recording of digital silence has no level: it is left as it is.
    const af::array sound = energy > 0.0f && peak > 0.0f;
    const af::array one = af::constant(1.0f, 1, count, f32);
    const af::array rms = af::sqrt(af::select(sound, energy / af::max(own.as(f32), one), one));
    const af::array reach = af::min(Amplitude(level.target_db) / rms, Amplitude(level.peak_db) / af::select(sound, peak, one));
    af::array gain = af::select(sound, af::min(reach, af::constant(Amplitude(level.most_gain_db), 1, count, f32)), one);
    gain.eval();
    if (gains) *gains = af::flat(gain);
    af::array out = clips * af::tile(gain, static_cast<unsigned>(samples));
    out.eval();
    return out;
}

}  // namespace cyxwiz::audio
