#include "clean_presentation.h"

#include "path_text.h"
#include "run_measure.h"
#include "sound_gain.h"
#include "sound_presentation.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <system_error>
#include <utility>

namespace cyxwiz::clean {

namespace {

constexpr const char* kDot = " \xC2\xB7 ";

std::string Hz(int rate) { return std::to_string(rate) + " Hz"; }

// Half a rate: "8000", "5512.5".
std::string HalfOf(int rate) { return std::to_string(rate / 2) + (rate % 2 ? ".5" : ""); }

// "10 s", "0.5 s", "1.02 s".
std::string Seconds(double seconds) {
    char text[32];
    std::snprintf(text, sizeof(text), "%.2f", seconds);
    std::string number = text;
    number.erase(number.find_last_not_of('0') + 1);
    if (number.back() == '.') number.pop_back();
    return number + " s";
}

std::string LevelDb(float level) {
    char text[32];
    std::snprintf(text, sizeof(text), "%g dB", level);
    return text;
}

std::string PieceText(const CleanModel::Facts& facts) {
    return Seconds(static_cast<double>(facts.pieces.piece) / facts.sample_rate);
}

std::string ChannelsWord(int channels) {
    return channels == 1 ? "one channel" : channels == 2 ? "two channels" : std::to_string(channels) + " channels";
}

std::string Percent(float percent) {
    char text[32];
    std::snprintf(text, sizeof(text), "%g %%", static_cast<double>(percent));
    return text;
}

bool SameFile(const std::filesystem::path& a, const std::filesystem::path& b) {
    if (a.empty() || b.empty()) return false;
    std::error_code error;
    return a == b || std::filesystem::equivalent(a, b, error);
}

// Below this the recording has hardly anything in common with the clean one.
constexpr double kHardlyAlikeDb = -15.0;

}  // namespace

model_window::Description Describe(const CleanModel::Facts& facts, const std::string& device) {
    model_window::Description model;
    model.checkpoint = facts.checkpoint;
    if (facts.mask_frames) {
        model.line = (facts.complex_mask ? "Complex mask" : "Magnitude mask") + std::string(kDot) +
                     GroupedCount(facts.mask_frames->Bins()) + " frequencies" + kDot + "hop " +
                     std::to_string(facts.mask_frames->HopLength());
    } else {
        model.line = "Gives the sound itself";
    }
    model.line += kDot + Hz(facts.sample_rate);
    const auto seconds = [&](int64_t samples) { return Seconds(static_cast<double>(samples) / facts.sample_rate); };
    model.details = {
        {"Reads", facts.input.empty() ? "the raw waveform" : facts.input},
        {"Mask", facts.mask_frames ? "n_fft " + std::to_string(facts.mask_frames->n_fft) + ", window " +
                                         std::to_string(facts.mask_frames->WinLength())
                                   : ""},
        {"Trained on", "clips of up to " + seconds(facts.trained_samples)},
        {"Device", device},
        {"Pieces", PieceText(facts) + ", each sharing " + seconds(facts.pieces.piece - facts.pieces.step) +
                       " with the next"},
        {"Short recordings", facts.any_length ? "as they are" : "with silence after their end, as in training"},
        {"Silence", facts.trained_without_silence
                        ? "stays in the cleaned file: the graph's Voice Activity took it out for training only"
                        : ""},
        {"Level", facts.trained_level_db ? "brought to " + LevelDb(*facts.trained_level_db) +
                                               " for the model, as in training, and back to the recording's own"
                                         : ""}};
    model.checks = {"The stored weights fit the stored graph",
                    "A recording becomes the model's input as the clips did in training"};
    return model;
}

std::string CleanBlocker(const CleanSession::Status& now, const clip::Recording* recording,
                         const std::string& device_busy) {
    return model_window::RunBlocker(now, "a noise removal model",
                                    recording ? recording->error : std::string("Choose a recording"), device_busy,
                                    "clean");
}

std::string SampleRateText(int recording_rate, int recording_channels, int model_rate) {
    const bool one = recording_channels == 1;
    if (recording_rate == model_rate && one)
        return "The recording, the model and the cleaned file all have " + Hz(model_rate) + " and one channel.";
    if (recording_rate == model_rate)
        return "The recording has " + ChannelsWord(recording_channels) +
               ". The model works with one, their average, and so does the cleaned file.";
    std::string text = "The recording has " + Hz(recording_rate) + (one ? "" : " and " + ChannelsWord(recording_channels)) +
                       ". The model works at " + Hz(model_rate) + (one ? "" : " with one") +
                       ", and so does the cleaned file: ";
    return text + (recording_rate > model_rate ? "what lies above " + HalfOf(model_rate) + " Hz is not kept."
                                               : "it holds nothing above the recording's " + HalfOf(recording_rate) +
                                                     " Hz.");
}

std::string LongRecordingsText(const CleanModel::Facts& facts) {
    const std::string pieces = " in pieces of " + PieceText(facts) + " that overlap and fade into each other, so the "
                               "model needs no more memory for an hour than for a minute.";
    if (facts.any_length) return "Cleaned" + pieces;
    return "This model takes clips of one length only, the one it was trained on. A recording is cleaned" + pieces;
}

ComparisonText Compared(const Cleaned& result) {
    ComparisonText text;
    if (!result.comparison) return text;
    const CleanComparison& with = *result.comparison;
    if (!with.error.empty()) {
        text.wrong = true;
        text.notes.push_back(with.error);
        return text;
    }
    const double ours = result.recording->Seconds();
    const std::string over = "the first " + SoundLengthText(with.compared_seconds);
    // A sample or two apart is the resampling's rounding.
    const bool other_length = std::abs(ours - with.seconds) >= 0.005;
    if (!with.before_db || !with.after_db) {
        text.wrong = true;
        text.notes.push_back((other_length ? "The clean recording is silent over " + over + ", the length both have"
                                           : std::string("The clean recording is silent")) +
                             ", so there is nothing to compare with.");
        return text;
    }
    RunMeasure gain = SiSdrGainMeasure(), level = gain;
    level.sign = false;  // a level, not a gain: no plus
    text.before = MeasureText(level, *with.before_db);
    text.after = MeasureText(level, *with.after_db);
    text.gain = MeasureText(gain, *with.after_db - *with.before_db);
    text.better = *with.after_db > *with.before_db;
    if (other_length)
        text.notes.push_back("The clean recording is " + SoundLengthText(with.seconds) + " long and yours " +
                             SoundLengthText(ours) + ": they are compared over " + over + ".");
    if (with.file_rate != result.recording->file_facts.sample_rate)
        text.notes.push_back("The clean recording has " + Hz(with.file_rate) + ": both are compared at the model's " +
                             Hz(result.recording->sample_rate) + ".");
    if (*with.before_db < kHardlyAlikeDb)
        text.notes.push_back("The two have hardly anything in common. The clean recording must be of the same moment, "
                             "start at the same time and run at the same speed.");
    return text;
}

const char* PlayingText(Heard heard) {
    return heard == Heard::After ? "plays the cleaned sound" : "plays the recording, at the same place";
}

float DrawnPeak(const Cleaned& result) { return std::max(result.recording->before_peaks.peak, result.after_peaks.peak); }

std::string WaveformCaption(const Cleaned& result) {
    return std::string("the recording, both drawn to the ") +
           (result.after_peaks.peak > result.recording->before_peaks.peak ? "cleaned sound's" : "recording's") + " peak";
}

std::string AfterCaption(const Cleaned& result) {
    return result.wish.noise_left > 0.0f ? "cleaned, with " + Percent(result.wish.noise_left) + " of the noise left in"
                                         : "cleaned";
}

std::string SpectrumCaption(int sample_rate) { return "0 to " + HalfOf(sample_rate) + " Hz" + kDot + "dB"; }

std::string OutdatedText(const Cleaned& result, const std::filesystem::path& recording, const CleanWish& wish,
                         bool working, const std::string& device_busy) {
    if (result.recording->file != recording) {
        const std::string below = "Below is still " + PathText(result.recording->file.filename()) + ".";
        return working ? below : below + " Press Clean for the recording chosen now.";
    }
    if (result.wish == wish || working) return {};
    if (!device_busy.empty())
        return "What you changed is heard and measured when the device is free: " + device_busy + ".";
    return "What you changed is not in the sound below. Press Clean.";
}

std::string SuggestedName(const std::filesystem::path& recording) {
    return PathText(recording.stem()) + "_cleaned.wav";
}

std::string ReplaceQuestion(const std::filesystem::path& file, const Cleaned& result) {
    const std::string name = PathText(file.filename());
    if (SameFile(file, result.recording->file))
        return name + " is the recording you cleaned. Replace it with the cleaned sound? The recording as it was is "
                      "then gone.";
    if (SameFile(file, result.wish.clean_recording))
        return name + " is the clean recording you compare with. Replace it with the cleaned sound?";
    return {};
}

}  // namespace cyxwiz::clean
