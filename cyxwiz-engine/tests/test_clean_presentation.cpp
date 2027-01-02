// What the window Clean a Recording says (clean_presentation.h; TOFIX251
// 251.21d), in the words of the approved board: the model's line and facts, the
// settings beside the result, the comparison with a clean recording and what to
// know about it, the captions, why Clean is off, when the sound below is not
// for what is chosen now, and the question before a file is replaced. No
// device, no model.

#include "audio_file_test_util.h"

#include "../src/core/clean_presentation.h"

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace fs = std::filesystem;
namespace clean = cyxwiz::clean;
using namespace cyxwiz;

namespace {

int failures = 0;

void Check(bool condition, const std::string& message) {
    std::printf("  %s %s\n", condition ? "ok  " : "FAIL", message.c_str());
    std::fflush(stdout);
    if (!condition) ++failures;
}

void Same(const std::string& got, const std::string& expected) {
    Check(got == expected, "'" + expected + "'" + (got == expected ? "" : ", got '" + got + "'"));
}

// The board's model.
CleanModel::Facts BoardModel() {
    CleanModel::Facts facts;
    facts.checkpoint = fs::path("runs") / "denoise-voices" / "best-0021";
    facts.sample_rate = 16000;
    facts.mask_frames.emplace();
    facts.mask_frames->sample_rate = 16000;
    facts.mask_frames->n_fft = 512;
    facts.mask_frames->win_length = 512;
    facts.mask_frames->hop_length = 128;
    facts.input = "Spectrogram";
    facts.trained_samples = 64000;
    facts.pieces = SoundPieces::Of(160000, 16000, 128);
    return facts;
}

// The board's recordings: 2.63 s, 48000 Hz in two channels, and the clean one.
Cleaned BoardResult() {
    auto recording = std::make_shared<CleanedRecording>();
    recording->file = fs::path("recordings") / "interview_street.wav";
    recording->file_facts.valid = true;
    recording->file_facts.sample_rate = 48000;
    recording->file_facts.channels = 2;
    recording->sample_rate = 16000;
    recording->before = std::make_shared<const std::vector<float>>(42080, 0.5f);
    recording->cleaned = std::make_shared<const std::vector<float>>(42080, 0.25f);
    recording->before_peaks.peak = 0.5f;
    recording->pieces = 1;
    Cleaned result;
    result.after = recording->cleaned;
    result.after_peaks.peak = 0.25f;
    result.recording = recording;
    result.wish.clean_recording = fs::path("recordings") / "interview_studio.wav";
    CleanComparison& with = result.comparison.emplace();
    with.name = "interview_studio.wav";
    with.file_rate = 48000;
    with.seconds = with.compared_seconds = 2.63;
    with.before_db = 5.0;
    with.after_db = 13.4;
    return result;
}

void TestModel() {
    std::puts("the model");
    const auto model = clean::Describe(BoardModel(), "CPU \xC2\xB7 Intel");
    Same(model_window::LoadedLine(model),
         "Magnitude mask \xC2\xB7 257 frequencies \xC2\xB7 hop 128 \xC2\xB7 16000 Hz \xC2\xB7 loaded, 2 checks passed");
    const auto name = model_window::NameOf(model.checkpoint);
    Check(name.name == "denoise-voices" && name.kind == "best checkpoint, epoch 21",
          "its name is its run's: " + name.name + ", " + name.kind);
    const auto fact = [&model](const std::string& key) {
        for (const auto& f : model.details)
            if (f.key == key) return f.value;
        return std::string("(none)");
    };
    Same(fact("Reads"), "Spectrogram");
    Same(fact("Mask"), "n_fft 512, window 512");
    Same(fact("Trained on"), "clips of up to 4 s");
    Same(fact("Device"), "CPU \xC2\xB7 Intel");
    Same(fact("Pieces"), "10 s, each sharing 1 s with the next");
    Same(fact("Short recordings"), "as they are");
    Same(fact("Silence"), "");

    CleanModel::Facts other = BoardModel();
    other.complex_mask = true;
    other.trained_without_silence = true;
    Same(clean::Describe(other, "").line,
         "Complex mask \xC2\xB7 257 frequencies \xC2\xB7 hop 128 \xC2\xB7 16000 Hz");
    other.mask_frames.reset();
    other.input.clear();
    const auto raw = clean::Describe(other, "");
    Same(raw.line, "Gives the sound itself \xC2\xB7 16000 Hz");
    const auto of_raw = [&raw](const std::string& key) {
        for (const auto& line : raw.details)
            if (line.key == key) return line.value;
        return std::string("(no line)");
    };
    Check(of_raw("Reads") == "the raw waveform" &&
              of_raw("Silence") == "stays in the cleaned file: the graph's Voice Activity took it out for training only",
          "a model of the raw waveform, and what its Voice Activity does not do here");
}

void TestSettings() {
    std::puts("beside the result");
    Same(clean::SampleRateText(48000, 2, 16000),
         "The recording has 48000 Hz and two channels. The model works at 16000 Hz with one, and so does the cleaned "
         "file: what lies above 8000 Hz is not kept.");
    Same(clean::SampleRateText(44100, 1, 16000),
         "The recording has 44100 Hz. The model works at 16000 Hz, and so does the cleaned file: what lies above 8000 Hz "
         "is not kept.");
    Same(clean::SampleRateText(8000, 1, 16000),
         "The recording has 8000 Hz. The model works at 16000 Hz, and so does the cleaned file: it holds nothing above "
         "the recording's 4000 Hz.");
    Same(clean::SampleRateText(16000, 6, 16000),
         "The recording has 6 channels. The model works with one, their average, and so does the cleaned file.");
    Same(clean::SampleRateText(16000, 1, 16000),
         "The recording, the model and the cleaned file all have 16000 Hz and one channel.");
    Same(clean::LongRecordingsText(BoardModel()),
         "Cleaned in pieces of 10 s that overlap and fade into each other, so the model needs no more memory for an hour "
         "than for a minute.");
    CleanModel::Facts fixed = BoardModel();
    fixed.any_length = false;
    fixed.pieces = SoundPieces::Of(64000, 16000, 128);
    Same(clean::LongRecordingsText(fixed),
         "This model takes clips of one length only, the one it was trained on. A recording is cleaned in pieces of 4 s "
         "that overlap and fade into each other, so the model needs no more memory for an hour than for a minute.");
    Same(clean::kFilesText, "Your recording is never changed. Nothing is saved unless you press Save WAV.");
}

void TestComparison() {
    std::puts("against the clean recording");
    Cleaned result = BoardResult();
    auto text = clean::Compared(result);
    Check(text.before == "5.0 dB" && text.after == "13.4 dB" && text.gain == "+8.4 dB" && text.better && !text.wrong &&
              text.notes.empty(),
          "the board's figures: " + text.before + ", " + text.after + ", " + text.gain);
    result.comparison->after_db = 3.0;
    text = clean::Compared(result);
    Check(text.gain == "-2.0 dB" && !text.better, "a model that made it worse: " + text.gain);

    result = BoardResult();
    result.comparison->seconds = 4.0;
    text = clean::Compared(result);
    Check(text.notes == std::vector<std::string>{"The clean recording is 4.00 s long and yours 2.63 s: they are compared "
                                                 "over the first 2.63 s."} &&
              !text.gain.empty(),
          "another length is said, and measured over what both have");
    result = BoardResult();
    result.comparison->file_rate = 44100;
    text = clean::Compared(result);
    Check(text.notes == std::vector<std::string>{"The clean recording has 44100 Hz: both are compared at the model's "
                                                 "16000 Hz."},
          "another sample rate is said");
    result = BoardResult();
    result.comparison->before_db = -31.0;
    result.comparison->after_db = -30.0;
    text = clean::Compared(result);
    Check(text.notes == std::vector<std::string>{"The two have hardly anything in common. The clean recording must be of "
                                                 "the same moment, start at the same time and run at the same speed."},
          "two recordings that are not of one moment, or run at different speeds");

    result = BoardResult();
    result.comparison->before_db.reset();
    result.comparison->after_db.reset();
    text = clean::Compared(result);
    Check(text.wrong && text.gain.empty() && text.before.empty() &&
              text.notes == std::vector<std::string>{"The clean recording is silent, so there is nothing to compare with."},
          "a silent one gives no figures");
    result.comparison->seconds = 60.0;
    text = clean::Compared(result);
    Check(text.wrong && text.notes == std::vector<std::string>{"The clean recording is silent over the first 2.63 s, the "
                                                               "length both have, so there is nothing to compare with."},
          "nor one that is silent as long as the recording lasts");
    result.comparison->error = "Cannot read 'interview_studio.wav': not a sound file";
    text = clean::Compared(result);
    Check(text.wrong && text.gain.empty() && text.notes == std::vector<std::string>{result.comparison->error},
          "one that cannot be read gives the reason");
    result.comparison.reset();
    text = clean::Compared(result);
    Check(!text.wrong && text.gain.empty() && text.notes.empty(), "without a clean recording there is nothing to say");
}

void TestCaptions() {
    std::puts("over the pictures");
    Cleaned result = BoardResult();
    Same(clean::WaveformCaption(result), "the recording, both drawn to the recording's peak");
    Same(clean::AfterCaption(result), "cleaned");
    Same(clean::SpectrumCaption(16000), "0 to 8000 Hz \xC2\xB7 dB");
    Same(clean::SpectrumCaption(11025), "0 to 5512.5 Hz \xC2\xB7 dB");
    Same(clean::PlayingText(clean::Heard::After), "plays the cleaned sound");
    Same(clean::PlayingText(clean::Heard::Before), "plays the recording, at the same place");
    Check(clean::DrawnPeak(result) == 0.5f, "both waveforms are drawn to 0.5");
    result.after_peaks.peak = 0.75f;
    Same(clean::WaveformCaption(result), "the recording, both drawn to the cleaned sound's peak");
    Check(clean::DrawnPeak(result) == 0.75f, "none leaves its picture");
    result.wish.noise_left = 12.5f;
    Same(clean::AfterCaption(result), "cleaned, with 12.5 % of the noise left in");
}

void TestWhen() {
    std::puts("when Clean can be pressed");
    CleanSession::Status now;
    clip::Recording recording;
    recording.name = "interview_street.wav";
    Same(clean::CleanBlocker(now, &recording, ""), "Load a noise removal model first");
    now.loaded = true;
    Same(clean::CleanBlocker(now, nullptr, ""), "Choose a recording");
    Same(clean::CleanBlocker(now, &recording, ""), "");
    Same(clean::CleanBlocker(now, &recording, "Training is using the device"),
         "Training is using the device; clean when it ends");
    recording.error = "interview_street.wav cannot be read";
    Same(clean::CleanBlocker(now, &recording, ""), "interview_street.wav cannot be read");
    now.job = CleanSession::Job::Running;
    Same(clean::CleanBlocker(now, &recording, ""), "Already working");

    std::puts("a sound that is not for what is chosen now");
    const Cleaned result = BoardResult();
    const fs::path file = result.recording->file, other = fs::path("recordings") / "market.wav";
    Same(clean::OutdatedText(result, file, result.wish, false, ""), "");
    Same(clean::OutdatedText(result, other, result.wish, false, ""),
         "Below is still interview_street.wav. Press Clean for the recording chosen now.");
    Same(clean::OutdatedText(result, other, result.wish, true, ""), "Below is still interview_street.wav.");
    CleanWish wish = result.wish;
    wish.noise_left = 10.0f;
    Same(clean::OutdatedText(result, file, wish, true, ""), "");
    Same(clean::OutdatedText(result, file, wish, false, "Training is using the device"),
         "What you changed is heard and measured when the device is free: Training is using the device.");
    Same(clean::OutdatedText(result, file, wish, false, ""), "What you changed is not in the sound below. Press Clean.");
}

void TestSaving(const fs::path& root) {
    std::puts("saving");
    Same(clean::SuggestedName(fs::path("recordings") / "interview_street.flac"), "interview_street_cleaned.wav");
    Cleaned result = BoardResult();
    auto recording = std::make_shared<CleanedRecording>(*result.recording);
    recording->file = root / "street.wav";
    result.recording = recording;
    result.wish.clean_recording = root / "studio.wav";
    for (const fs::path& file : {recording->file, result.wish.clean_recording})
        cyxwiz::test::WriteAudio(file, cyxwiz::test::kWav, 8000, cyxwiz::test::Tone(80, 440.0, 8000));
    Same(clean::ReplaceQuestion(root / "street_cleaned.wav", result), "");
    const std::string asked =
        "street.wav is the recording you cleaned. Replace it with the cleaned sound? The recording as it was is then gone.";
    Same(clean::ReplaceQuestion(root / "street.wav", result), asked);
    fs::create_directories(root / "sub");
    Same(clean::ReplaceQuestion(root / "sub" / ".." / "street.wav", result), asked);
    Same(clean::ReplaceQuestion(root / "studio.wav", result),
         "studio.wav is the clean recording you compare with. Replace it with the cleaned sound?");
    result.wish.clean_recording.clear();
    Same(clean::ReplaceQuestion(root / "studio.wav", result), "");
}

}  // namespace

int main() {
    std::puts("test_clean_presentation");
    const fs::path root = fs::temp_directory_path() /
                          ("cyxwiz_clean_words_" +
                           std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::create_directories(root);
    TestModel();
    TestSettings();
    TestComparison();
    TestCaptions();
    TestWhen();
    try {
        TestSaving(root);
    } catch (const std::exception& e) {
        Check(false, std::string("threw: ") + e.what());
    }
    std::error_code ec;
    fs::remove_all(root, ec);
    std::printf("%s\n", failures ? ("FAILED: " + std::to_string(failures) + " checks").c_str() : "all checks passed");
    return failures ? 1 : 0;
}
