#pragma once

// What the window Clean a Recording says besides model_window_presentation.h:
// the model's facts, why Clean is off, the settings beside the result and what
// it was compared with. Pure: no ImGui, no device, no model.

#include "clean_model.h"
#include "clean_session.h"
#include "clip_preview.h"
#include "model_window_presentation.h"

#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace cyxwiz::clean {

// Its line: "Magnitude mask · 257 frequencies · hop 128 · 16000 Hz".
model_window::Description Describe(const CleanModel::Facts& facts, const std::string& device);

// Why Clean is off, "" when it can be pressed. `recording`: the one chosen, or
// null. `device_busy`: DeviceBusy's.
std::string CleanBlocker(const CleanSession::Status& now, const clip::Recording* recording,
                         const std::string& device_busy);

// The rates and channels of the recording and of the file the window saves:
// "The recording has 48000 Hz and two channels. The model works at 16000 Hz
// with one, and so does the cleaned file: what lies above 8000 Hz is not kept."
std::string SampleRateText(int recording_rate, int recording_channels, int model_rate);
// "Cleaned in pieces of 10 s that overlap and fade into each other, ...".
std::string LongRecordingsText(const CleanModel::Facts& facts);
inline constexpr const char* kFilesText =
    "Your recording is never changed. Nothing is saved unless you press Save WAV.";

// The figures against the clean recording and what to know about them; all
// empty for a result without one.
struct ComparisonText {
    std::string before, after, gain;  // "5.0 dB", "13.4 dB", "+8.4 dB"; empty: there are none
    bool better = false;              // the gain is above 0
    std::vector<std::string> notes;   // plain words, each its own paragraph
    bool wrong = false;               // the notes say why there are no figures
};
ComparisonText Compared(const Cleaned& result);

// Which of the two sounds Play plays.
enum class Heard { After, Before };
const char* PlayingText(Heard heard);
// "the recording, both drawn to the recording's peak"; the louder one's, when
// that is the cleaned sound. Both waveforms get that peak.
std::string WaveformCaption(const Cleaned& result);
float DrawnPeak(const Cleaned& result);
// "cleaned", "cleaned, with 20 % of the noise left in".
std::string AfterCaption(const Cleaned& result);
// "0 to 8000 Hz · dB".
std::string SpectrumCaption(int sample_rate);

// Said while the result is not for what is chosen now: another recording, or a
// wish that waits for the device or was stopped; "" when it is. `working`: a
// job runs, whose result follows.
std::string OutdatedText(const Cleaned& result, const std::filesystem::path& recording, const CleanWish& wish,
                         bool working, const std::string& device_busy);

// "interview_street_cleaned.wav".
std::string SuggestedName(const std::filesystem::path& recording);
// Saving to `file` would replace the recording itself or the clean one it is
// compared with: what to ask first; "" when it would not.
std::string ReplaceQuestion(const std::filesystem::path& file, const Cleaned& result);

}  // namespace cyxwiz::clean
