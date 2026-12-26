#pragma once

// The spectrum of a sound of any length as a picture: its frequencies from 0 to
// half its sample rate over time, in dB. Two sounds can be drawn to one scale,
// so that a quieter one looks quieter (Clean a Recording). No ImGui.

#include "sound_presentation.h"

#include <cstddef>
#include <vector>

namespace cyxwiz {

// The power of each column and frequency: the largest of the frames that share
// a column, so a short sound in a long recording stays visible.
struct SpectrumColumns {
    size_t width = 0, bins = 0;
    std::vector<float> power;  // [width, bins], column by column
    float highest = 0.0f;
};
// Frames of about 32 ms, four to a frame's length, computed on the calling
// thread's device a part of the sound at a time: the memory does not grow with
// its length. Empty for no samples.
SpectrumColumns SpectrumOf(const std::vector<float>& samples, int sample_rate, size_t max_width = kMaxMelPictureWidth);

// The dB below the highest that a picture shows.
inline constexpr float kSpectrumDecibels = 80.0f;
// `columns` with the power `highest` at the top of the scale and
// kSpectrumDecibels below it at the bottom.
MelPicture SpectrumPictureOf(const SpectrumColumns& columns, float highest);

}  // namespace cyxwiz
