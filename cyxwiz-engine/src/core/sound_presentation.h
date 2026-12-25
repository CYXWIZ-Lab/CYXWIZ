#pragma once

// What a sound looks like on screen: its waveform as the lowest and highest
// sample per pixel column, its Mel as a picture, and its times and levels in
// words. Shared by the Speak window and the Asset Browser's clip preview.
// Pure: no ImGui, no device.

#include <cyxwiz/audio_dsp.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cyxwiz {

// The waveform in columns: the lowest and highest sample of each.
struct WaveformPeaks {
    std::vector<float> low, high;
    float peak = 0.0f;  // the largest |sample|
};
// Kept once per sound; the screen's columns are made from it (FitPeaks).
inline constexpr size_t kKeptPeakColumns = 4096;
// The peaks of `samples` in `columns` columns, or one a sample when there are
// fewer samples. No sample is left out.
WaveformPeaks PeaksOf(const std::vector<float>& samples, size_t columns = kKeptPeakColumns);
// The same waveform in at most `columns` columns.
WaveformPeaks FitPeaks(const WaveformPeaks& peaks, size_t columns);

// A Mel, or a spectrum (sound_spectrum.h), as a picture: values 0 (its lowest)
// to 1 (its highest), row by row, the highest band on top.
struct MelPicture {
    size_t width = 0, height = 0;
    std::vector<float> values;
};
// The widest picture made: a longer Mel shows the largest of the frames that
// share a column, so a short sound stays visible.
inline constexpr size_t kMaxMelPictureWidth = 2048;
// Of [frames, bins] values, row by row. Empty when there are none.
MelPicture MelPictureOf(const std::vector<float>& mel, size_t frames, size_t bins,
                        size_t max_width = kMaxMelPictureWidth);

// The peak and the RMS of `samples`, 1 at full scale.
struct SoundLevel {
    double peak = 0.0, rms = 0.0;
};
SoundLevel LevelOf(const std::vector<float>& samples);
// "peak -7.9 dBFS · RMS -28.9 dBFS"; "silent".
std::string LevelText(const SoundLevel& level);

// "0.80 s", "3:20.5".
std::string SoundLengthText(double seconds);
// "0.50 / 0.80 s", "1:05 / 3:20": where a sound of `length` seconds is.
std::string SoundPositionText(double position, double length);
// Round times from 0 up to `length`, at most `most` of them (2 or more).
struct TimeMark {
    double seconds;
    std::string label;  // "0", "0.2", ..., the last with its unit: "0.8 s"
};
std::vector<TimeMark> TimeMarksOf(double length, size_t most = 6);

// "dB", "natural log", "linear".
const char* ScaleWord(audio::FeatureScale scale);
// "n_fft 256, hop 64, 40 HTK bins, dB top 80"; `scale`: the word for a scale
// that is none of the spec's (PCEN).
std::string MelSettingsText(const audio::AudioFeatureSpec& spec, const char* scale = nullptr);

// "6,405".
std::string GroupedCount(int64_t value);
// "1 frame", "1,001 frames".
std::string Counted(int64_t count, const char* one);

}  // namespace cyxwiz
