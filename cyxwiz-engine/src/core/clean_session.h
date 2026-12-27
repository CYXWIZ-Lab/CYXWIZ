#pragma once

// The work of the window Clean a Recording: loads a trained noise removal model
// and cleans a recording with it on a worker (model_window_session.h), with
// everything the window draws of it. What only follows from the cleaned sound
// (how much of the noise is left in, the comparison with a clean recording) is
// worked out again without the model running again.

#include "clean_model.h"
#include "model_window_session.h"
#include "sound_presentation.h"

#include <cyxwiz/audio_processing.h>

#include <cstddef>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace cyxwiz {

// What a recording is cleaned to and measured against.
struct CleanWish {
    float noise_left = 0.0f;               // percent of what the model took out that stays in
    std::filesystem::path clean_recording;  // of the same moment, to compare with; empty: none
    bool operator==(const CleanWish&) const = default;
};

// One channel of samples, shared with the player and the file writer.
using SoundSamples = std::shared_ptr<const std::vector<float>>;
// `cleaned` with `percent` of what the model took out put back: cleaned +
// percent / 100 x (before - cleaned). 0 is `cleaned` itself and 100 is `before`.
SoundSamples WithNoiseLeft(const SoundSamples& before, const SoundSamples& cleaned, float percent);

// How close to the clean recording the sound is, before and after.
struct CleanComparison {
    std::string error;  // why there is no comparison: the clean recording cannot be read, ...
    std::string name;   // its file's
    int file_rate = 0;
    double seconds = 0.0;           // its length
    double compared_seconds = 0.0;  // the length both have
    // SI-SDR over that length, in dB (SiSdrOf); unset: the clean recording is silent there.
    std::optional<double> before_db, after_db;
};

// A recording as the model heard it and what the model made of it, both one
// channel at `sample_rate`.
struct CleanedRecording {
    std::filesystem::path file;
    AudioFileFacts file_facts;  // the recording's own rate, channels and length
    int sample_rate = 0;
    SoundSamples before, cleaned;
    WaveformPeaks before_peaks;
    MelPicture before_spectrum;
    float highest_power = 0.0f;  // of before_spectrum: both spectra are drawn to it
    size_t pieces = 0;           // it was cleaned in

    double Seconds() const {
        return sample_rate > 0 && before ? static_cast<double>(before->size()) / sample_rate : 0.0;
    }
};

struct Cleaned {
    std::shared_ptr<const CleanedRecording> recording;
    CleanWish wish;
    SoundSamples after;  // the cleaned sound with the noise the wish leaves in
    WaveformPeaks after_peaks;
    MelPicture after_spectrum;
    std::optional<CleanComparison> comparison;  // unset: no clean recording was given
    // The clean recording at sample_rate, kept for the next wish; null without one.
    SoundSamples clean;
};

class CleanSession : public ModelSession<CleanModel, Cleaned> {
public:
    explicit CleanSession(ModelProgress watch = {});
    // Cleans `recording` with the loaded model. "" when it started, else why
    // not. The last result stays until this one is there.
    std::string Clean(const std::filesystem::path& recording, const CleanWish& wish);
    // The last result for another wish, without the model running.
    std::string Change(const CleanWish& wish);
};

}  // namespace cyxwiz
