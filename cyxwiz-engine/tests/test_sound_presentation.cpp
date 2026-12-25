// What the Speak window and a recording's preview say and draw (TOFIX251
// 251.19): waveform columns, Mel pictures, times and levels
// (sound_presentation.h); a recording's facts, its first minute, its header
// and its two Mels against the DSP core (clip_preview.h); what every window
// that runs a model says (model_window_presentation.h) and the Speak window's
// own words (speak_presentation.h). Runs on the device
// CYXWIZ_TEST_ARRAYFIRE_BACKEND asks for.

#include "audio_file_test_util.h"
#include "oracle/training_oracle_test.h"
#include "paired_speech_graph_test_util.h"

#include "../src/core/audio_features.h"
#include "../src/core/clip_preview.h"
#include "../src/core/model_window_presentation.h"
#include "../src/core/sound_presentation.h"
#include "../src/core/speak_presentation.h"

#include <arrayfire.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

namespace fs = std::filesystem;
namespace paired = cyxwiz::test::paired_graph;
namespace speak = cyxwiz::speak;
namespace model_window = cyxwiz::model_window;
namespace clip = cyxwiz::clip;
using namespace cyxwiz;
using T = ::gui::NodeType;
using Job = SpeakSession::Job;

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

bool Has(const std::string& text, const std::string& part) { return text.find(part) != std::string::npos; }

void TestPeaks() {
    std::puts("waveform columns");
    std::vector<float> samples(10007, 0.1f);
    samples[0] = 0.5f;
    samples[5000] = -0.9f;
    samples[10006] = 0.8f;
    const WaveformPeaks kept = PeaksOf(samples);
    Check(kept.low.size() == kKeptPeakColumns && kept.high.size() == kKeptPeakColumns && kept.peak == 0.9f,
          "a long sound has the kept columns, and its peak");
    Check(kept.high.front() == 0.5f && kept.high.back() == 0.8f &&
              *std::min_element(kept.low.begin(), kept.low.end()) == -0.9f,
          "its first, its last and its lowest sample are in them");
    for (const size_t columns : {size_t{1}, size_t{7}, size_t{800}, size_t{4095}}) {
        const WaveformPeaks fitted = FitPeaks(kept, columns);
        Check(fitted.low.size() == columns && fitted.high.front() >= 0.5f && fitted.high.back() == 0.8f &&
                  *std::min_element(fitted.low.begin(), fitted.low.end()) == -0.9f && fitted.peak == 0.9f,
              "so they are in " + std::to_string(columns));
    }
    const WaveformPeaks few = PeaksOf({0.1f, -0.2f, 0.3f});
    Check(few.low == std::vector<float>{0.1f, -0.2f, 0.3f} && few.high == few.low && FitPeaks(few, 900).low == few.low,
          "fewer samples than columns: one a sample");
    Check(PeaksOf({}).low.empty() && FitPeaks({}, 100).low.empty(), "no samples: no columns");
}

void TestMelPicture() {
    std::puts("Mel pictures");
    // 3 frames of 2 bins: bin 0 is the lowest band.
    const MelPicture picture = MelPictureOf({-80, -40, -60, 0, -80, -20}, 3, 2);
    Check(picture.width == 3 && picture.height == 2 &&
              picture.values == std::vector<float>{0.5f, 1.0f, 0.75f, 0.0f, 0.25f, 0.0f},
          "a frame a column, the highest band on top, 0 to 1");
    std::vector<float> longer(5000 * 2, -80.0f);
    longer[3333 * 2 + 1] = 0.0f;
    const MelPicture narrowed = MelPictureOf(longer, 5000, 2);
    Check(narrowed.width == kMaxMelPictureWidth &&
              std::count(narrowed.values.begin(), narrowed.values.begin() + narrowed.width, 1.0f) == 1,
          "a long one is narrowed, and a short sound stays in it");
    Check(MelPictureOf({5, 5, 5, 5}, 2, 2).values == std::vector<float>(4, 0.0f), "all the same: the scale's low end");
    Check(MelPictureOf({}, 0, 0).width == 0 && MelPictureOf({1, 2, 3}, 2, 2).width == 0,
          "nothing, or a wrong size: no picture");
}

void TestWords() {
    std::puts("times, levels and counts");
    Same(SoundLengthText(0.8006), "0.80 s");
    Same(SoundLengthText(59.996), "1:00.0");
    Same(SoundLengthText(200.46), "3:20.5");
    Same(SoundPositionText(0.0, 0.8), "0.00 / 0.80 s");
    Same(SoundPositionText(0.9, 0.8), "0.80 / 0.80 s");
    Same(SoundPositionText(65.9, 200.0), "1:05 / 3:20");
    const auto labels = [](double length, size_t most) {
        std::string text;
        for (const auto& mark : TimeMarksOf(length, most)) text += (text.empty() ? "" : "|") + mark.label;
        return text;
    };
    Same(labels(0.801, 6), "0|0.2|0.4|0.6|0.8 s");
    Same(labels(0.801, 9), "0|0.1|0.2|0.3|0.4|0.5|0.6|0.7|0.8 s");
    Same(labels(60.0, 6), "0|20|40|60 s");
    Same(labels(0.02, 5), "0|0.005|0.010|0.015|0.020 s");
    Same(labels(0.0, 6), "");
    for (const double length : {0.003, 0.7, 3.0, 9.99, 47.0, 60.0})
        for (const size_t most : {size_t{2}, size_t{5}, size_t{9}}) {
            const auto marks = TimeMarksOf(length, most);
            if (marks.empty() || marks.size() > most || marks.back().seconds > length + 1e-9)
                Check(false, "the marks of " + std::to_string(length) + " s fit in " + std::to_string(most));
        }
    Same(LevelText(LevelOf({0.5f, -0.5f, 0.5f, -0.5f})), "peak -6.0 dBFS \xC2\xB7 RMS -6.0 dBFS");
    Same(LevelText(LevelOf({1.0f, 0.0f})), "peak 0.0 dBFS \xC2\xB7 RMS -3.0 dBFS");
    Same(LevelText(LevelOf({0.0f, 0.0f})), "silent");
    Same(GroupedCount(0) + " " + GroupedCount(999) + " " + GroupedCount(6405) + " " + GroupedCount(1234567) + " " +
             GroupedCount(-1234),
         "0 999 6,405 1,234,567 -1,234");
    Same(Counted(1, "frame") + ", " + Counted(1001, "frame"), "1 frame, 1,001 frames");
}

// --- Recordings ---------------------------------------------------------

AudioPreprocessingConfig ConfigOf(const audio::AudioFeatureSpec& spec) {
    AudioPreprocessingConfig config;
    config.has_feature_node = true;
    config.feature_type = AudioFeatureType::MelSpectrogram;
    config.spec = spec;
    return config;
}

// The DSP core's own Mel of the samples, as a picture.
MelPicture CoreMel(const std::vector<float>& samples, const audio::AudioFeatureSpec& spec) {
    const af::array mel = audio::MelSpectrogram(af::array(static_cast<dim_t>(samples.size()), samples.data()), spec);
    std::vector<float> values(static_cast<size_t>(mel.elements()));
    mel.host(values.data());
    return MelPictureOf(values, static_cast<size_t>(mel.dims(1)), static_cast<size_t>(mel.dims(0)));
}

double Off(const MelPicture& a, const MelPicture& b) {
    if (a.width != b.width || a.height != b.height || a.values.empty()) return 1e9;
    double off = 0.0;
    for (size_t i = 0; i < a.values.size(); ++i)
        off = std::max(off, std::abs(static_cast<double>(a.values[i]) - b.values[i]));
    return off;
}

void TestRecordings(const fs::path& root) {
    std::puts("a recording");
    const auto tone = cyxwiz::test::Tone(6405, 440.0, 8000, 0.5);
    const fs::path file = root / "clip.wav";
    AudioProcessing::WriteAudioFile(file, tone, 8000);
    const AudioFileHeader header = AudioProcessing::ReadAudioHeader(file);
    Check(header.valid && header.sample_rate == 8000 && header.channels == 1 && header.frames == 6405 &&
              header.sample_format == "16-bit",
          "its header");
    const clip::Sound sound = clip::ReadSound(file);
    Check(sound.error.empty() && !sound.cut && sound.samples && sound.samples->size() == 6405 &&
              sound.sample_rate == 8000 && !sound.peaks.low.empty(),
          "all of it is read");
    Same(sound.length, "0.80 s \xC2\xB7 6,405 samples");
    Same(sound.format, "WAV \xC2\xB7 8000 Hz \xC2\xB7 mono \xC2\xB7 16-bit");
    Check(Has(sound.level, "peak -6.0 dBFS \xC2\xB7 RMS -9.0 dBFS"), sound.level);
    AudioProcessing::WriteAudioFile(root / "float.wav", tone, 8000, WavFormat::Float32);
    Check(Has(clip::ReadSound(root / "float.wav").format, "32-bit float"), "a float file says so");

    std::puts("a long one");
    const auto minute = [&](size_t samples) {
        std::vector<float> long_one(samples, 0.25f);
        long_one.back() = -0.75f;
        AudioProcessing::WriteAudioFile(root / "long.wav", long_one, 1000);
        return clip::ReadSound(root / "long.wav");
    };
    const clip::Sound whole = minute(60000);
    Check(!whole.cut && whole.samples->size() == 60000 && whole.peaks.peak == 0.75f, "60 s are shown whole");
    const clip::Sound cut = minute(60001);
    Check(cut.cut && cut.samples->size() == 60000 && cut.peaks.peak == 0.25f,
          "one sample more: the first 60 s, and it says so");
    Same(cut.length, "1:00.0 \xC2\xB7 60,001 samples");

    std::puts("by its header alone");
    Same(clip::ReadRecording(file).facts, "0.80 s \xC2\xB7 8000 Hz");
    test::WriteAudio(root / "stereo.wav", test::kWav, 8000, std::vector<float>(2 * 21040, 0.1f), 2);
    const clip::Recording stereo = clip::ReadRecording(root / "stereo.wav");
    Check(stereo.error.empty() && stereo.name == "stereo.wav" && stereo.header.channels == 2 &&
              stereo.header.frames == 21040 && stereo.Seconds() == 2.63,
          "two channels are one length");
    Same(stereo.facts, "2.63 s \xC2\xB7 8000 Hz \xC2\xB7 stereo");

    std::puts("files that are not recordings");
    std::ofstream(root / "text.wav") << "not a sound";
    Check(Has(clip::ReadSound(root / "text.wav").error, "Cannot read the recording") &&
              !AudioProcessing::ReadAudioHeader(root / "text.wav").valid,
          clip::ReadSound(root / "text.wav").error);
    std::ofstream(root / "song.m4a") << "x";
    Check(Has(clip::ReadSound(root / "song.m4a").error, "does not read M4A files. It reads WAV"),
          clip::ReadSound(root / "song.m4a").error);
    Check(!clip::ReadSound(root / "gone.wav").error.empty(), clip::ReadSound(root / "gone.wav").error);
    for (const char* name : {"text.wav", "song.m4a", "gone.wav"}) {
        const clip::Recording none = clip::ReadRecording(root / name);
        Check(none.name == name && none.facts.empty() && none.error == clip::ReadSound(root / name).error,
              std::string(name) + ": its header alone says the same");
    }

    std::puts("its Mel");
    const auto finer = clip::FinerSpec(8000);
    Check(finer.n_fft == 256 && finer.HopLength() == 64 && clip::FinerSpec(16000).n_fft == 512 &&
              clip::FinerSpec(44100).n_fft == 1024 && clip::FinerSpec(1).n_fft == 32,
          "the finer view's frames are about 32 ms");
    const clip::Mel fine = clip::FinerMel(sound);
    Check(fine.error.empty() && fine.picture.width == 101 && fine.picture.height == 40 &&
              Off(fine.picture, CoreMel(*sound.samples, finer)) < 1e-4,
          "the finer Mel is the DSP core's " + fine.error);
    Same(fine.caption,
         "n_fft 256, hop 64, 40 HTK bins, dB top 80 \xC2\xB7 101 frames \xC2\xB7 a view setting only, the graph is "
         "unchanged");

    paired::Graph g = paired::SpeechFramesGraph(8, 12).g;
    const auto graph = clip::FindGraphMel(g.nodes, g.links, "voices");
    Check(graph && graph->node == "Mel" && graph->graph == "voices" && graph->error.empty(),
          "the graph's Mel node is found");
    if (!graph) return;
    clip::GraphMel own = *graph;
    own.sample_rate = 0;
    const auto expected = AudioFeatureSpecOf(own.config, 8000);
    const clip::Mel as_graph = clip::MelOfGraph(sound, own);
    Check(as_graph.error.empty() && as_graph.picture.height == 12 &&
              Off(as_graph.picture, CoreMel(*sound.samples, expected)) < 1e-4,
          "as the graph's: the DSP core's Mel at its settings " + as_graph.error);
    Check(as_graph.caption.rfind("voices's Mel: " + MelSettingsText(expected), 0) == 0, as_graph.caption);
    own.sample_rate = 16000;
    const clip::Mel at_rate = clip::MelOfGraph(sound, own);
    Check(at_rate.error.empty() && at_rate.picture.width > as_graph.picture.width * 19 / 10 &&
              Has(at_rate.caption, "at 16000 Hz"),
          "at the Data Input's rate, as training hears it: " + at_rate.caption);
    own.error = "n_fft must be 2 or more";
    Same(clip::MelOfGraph(sound, own).error, "No Mel: n_fft must be 2 or more");
    clip::Sound tiny = sound;
    tiny.samples = std::make_shared<const std::vector<float>>(3, 0.1f);
    Check(clip::FinerMel(tiny).error.empty() && clip::FinerMel(tiny).picture.width == 3,
          "3 samples: padded as in training, not an error");

    auto& mel =
        *std::find_if(g.nodes.begin(), g.nodes.end(), [](const auto& n) { return n.type == T::MelSpectrogram; });
    mel.parameters["hop_length"] = "100";
    const auto changed = clip::FindGraphMel(g.nodes, g.links, "voices");
    Check(changed && changed->key != graph->key, "another setting: another key");
    mel.parameters["n_fft"] = "-4";
    const auto wrong = clip::FindGraphMel(g.nodes, g.links, "voices");
    Check(wrong && !wrong->error.empty(), "a node whose settings are wrong says why");
    Check(!clip::FindGraphMel({}, {}, ""), "no graph: no Mel");
}

// --- The Speak window ---------------------------------------------------

SpeakModel::Facts SomeFacts() {
    SpeakModel::Facts facts;
    facts.speakers = {"ann", "bob"};
    facts.characters = {" ", "a", "c", "t"};
    facts.mel.sample_rate = 8000;
    facts.mel.n_fft = 256;
    facts.mel.hop_length = 64;
    facts.mel.n_mels = 40;
    facts.mel.scale = audio::FeatureScale::Decibel;
    facts.mel_output = "Mel out";
    facts.max_characters = 12;
    facts.max_frames = 7000;
    return facts;
}

void TestModelWindowWords() {
    std::puts("a window that runs a model: which one");
    const auto name = [](const char* path) {
        const auto n = model_window::NameOf(fs::path(path));
        return n.name + " / " + n.kind;
    };
    Same(name("checkpoints/tiny_tts/best-0012"), "tiny_tts / best checkpoint, epoch 12");
    Same(name("checkpoints/tiny_tts/best-0012/"), "tiny_tts / best checkpoint, epoch 12");
    Same(name("checkpoints/tiny_tts/resume-0003-0040"), "tiny_tts / checkpoint, epoch 3");
    Same(name("checkpoints/tiny_tts"), "tiny_tts / ");
    Same(name("best-of-all"), "best-of-all / ");
    Same(model_window::LoadedLine({"", "8000 Hz", {}, {"one", "two"}}), "8000 Hz \xC2\xB7 loaded, 2 checks passed");
    Same(model_window::LoadedLine({"", "8000 Hz", {}, {"one"}}), "8000 Hz \xC2\xB7 loaded, 1 check passed");
    Same(model_window::WaitingLine("runs/tiny_tts/best-0012", "Training is using the device"),
         "tiny_tts loads when the device is free: Training is using the device.");
    Same(model_window::WaitingLine("runs/tiny_tts", ""), "tiny_tts loads when the device is free.");

    std::puts("a window that runs a model: its job");
    using State = ModelWindowSession::State;
    const auto blocker = [](const State& now, const char* input = "", const char* busy = "") {
        return model_window::RunBlocker(now, "a speech model", input, busy, "generate");
    };
    State now;
    Same(blocker(now), "Load a speech model first");
    now.job = Job::Loading;
    Same(blocker(now), "The model is loading");
    now.stage = "Compiling its graph";
    now.step = 1;
    now.steps = 3;
    Check(model_window::StageOf(now).text == "Compiling its graph" &&
              std::abs(model_window::StageOf(now).fraction - 1.0f / 3.0f) < 1e-6f,
          "a load's steps are its bar, not its words");
    now = {};
    now.loaded = true;
    Same(blocker(now), "");
    Same(blocker(now, "Type the text to speak", "Train is running on the model"), "Type the text to speak");
    Same(blocker(now, "", "Train is running on the model"), "Train is running on the model; generate when it ends");
    now.job = Job::Running;
    Same(blocker(now), "Already working");
    Same(model_window::StageOf(now).text, "Starting");
    now.stage = "Turning the Mel into sound";
    now.step = 8;
    now.steps = 32;
    Check(model_window::StageOf(now).text == "Turning the Mel into sound, 8 of 32" &&
              model_window::StageOf(now).fraction == 0.25f,
          model_window::StageOf(now).text);
    now.stage = "Making the Mel";
    now.step = 0;
    now.steps = 1;
    Same(model_window::StageOf(now).text, "Making the Mel");
    now.stopping = true;
    Check(blocker(now) == "Stopping" && model_window::StageOf(now).text == "Stopping", "Stopping");
    now.stopping = false;
    now.job = Job::None;
    Check(model_window::StageOf(now).text.empty(), "no job, no stage");

    std::puts("a window that runs a model: Save WAV");
    AudioWriteResult written;
    written.valid = true;
    Same(model_window::SavedText(written, fs::path("out") / "speech.wav"), "Saved speech.wav");
    written.clipped = 2;
    Same(model_window::SavedText(written, "speech.wav"),
         "Saved speech.wav \xC2\xB7 2 samples beyond full scale, written at full scale");
    AudioWriteResult not_written;
    Same(model_window::SavedText(not_written, "speech.wav"), "speech.wav was not saved: it was stopped");
    not_written.error_message = "the disk is full";
    Same(model_window::SavedText(not_written, "speech.wav"), "speech.wav was not saved: the disk is full");
}

void TestSpeakWords() {
    std::puts("the Speak window: the model");
    auto facts = SomeFacts();
    facts.checkpoint = "runs/tiny_tts/best-0012";
    Same(speak::Describe(facts, "CPU").line,
         "40 mel bins \xC2\xB7 hop 64 \xC2\xB7 8000 Hz \xC2\xB7 4 characters \xC2\xB7 2 speakers");
    facts.speakers.clear();
    const auto described = speak::Describe(facts, "CPU");
    Same(model_window::LoadedLine(described),
         "40 mel bins \xC2\xB7 hop 64 \xC2\xB7 8000 Hz \xC2\xB7 4 characters \xC2\xB7 loaded, 2 checks passed");
    Check(described.checkpoint == facts.checkpoint, "and its folder");
    std::string characters;
    for (const auto& fact : described.details)
        if (fact.key == "Characters") characters = fact.value;
    Same(characters, "space, a, c, t");

    std::puts("the Speak window: the text");
    const auto vocabulary = speak::VocabularyOf(facts);
    const auto check = [&](const std::string& text) { return speak::CheckText(text, facts, vocabulary); };
    auto text = check("  A Cat\n");
    Check(text.characters == 5 && text.refusal.empty() && text.unknown.empty(), "trimmed and lowered, as in training");
    Same(text.line, "5 characters \xC2\xB7 all in the model's vocabulary");
    text = check("c4t 4\xC3\xA9");
    Check(text.refusal.empty() && text.unknown.size() == 2, "unknown characters do not stop it");
    Same(text.line, "6 characters \xC2\xB7 the model never saw '4' x2, '\xC3\xA9': spoken as unknown, not skipped");
    Same(check(" \n").refusal, "Type the text to speak");
    Check(check("a cat a cat a").line == "13 characters; this model speaks at most 12 at once" &&
              Has(check("a cat a cat a").refusal, "at most 12 characters"),
          "too long a text is refused before Generate");
    Check(check("a cat a cata").refusal.empty(), "and the longest is not");
    Same(check("ca\xFF").refusal, "The text is not valid UTF-8");

    std::puts("the Speak window: Generate");
    SpeakSession::Status now;
    const auto good = check("a cat");
    Same(speak::GenerateBlocker(now, good, ""), "Load a speech model first");
    now.loaded = true;
    Same(speak::GenerateBlocker(now, good, ""), "");
    Same(speak::GenerateBlocker(now, check(""), ""), "Type the text to speak");
    Same(speak::GenerateBlocker(now, good, "Train is running on the model"),
         "Train is running on the model; generate when it ends");

    std::puts("the Speak window: the result");
    SpokenAudio spoken;
    spoken.text = "a cat";
    spoken.sample_rate = 8000;
    spoken.samples.assign(6400, 0.0f);
    spoken.frames = 101;
    spoken.bins = 40;
    Same(speak::ResultLine(spoken, "ann"),
         "\xE2\x80\x9C"
         "a cat\xE2\x80\x9D \xC2\xB7 ann \xC2\xB7 0.80 s \xC2\xB7 101 frames");
    Same(speak::ResultLine(spoken, ""), "\xE2\x80\x9C" "a cat\xE2\x80\x9D \xC2\xB7 0.80 s \xC2\xB7 101 frames");
    Same(speak::MelCaption(spoken, audio::FeatureScale::Decibel), "40 bins \xC3\x97 101 frames \xC2\xB7 dB");
}

}  // namespace

int main() {
    if (!cyxwiz::test::BeginTrainingOracleTest("test_sound_presentation")) return 1;
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const fs::path root = fs::temp_directory_path() / ("cyxwiz_sound_" + std::to_string(stamp));
    fs::create_directories(root);
    try {
        TestPeaks();
        TestMelPicture();
        TestWords();
        TestRecordings(root);
        TestModelWindowWords();
        TestSpeakWords();
    } catch (const std::exception& e) {
        Check(false, std::string("threw: ") + e.what());
    }
    std::error_code ec;
    fs::remove_all(root, ec);
    std::printf("%s\n", failures ? ("FAILED: " + std::to_string(failures) + " checks").c_str() : "all checks passed");
    return failures ? 1 : 0;
}
