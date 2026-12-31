// A trained speech model speaks from its checkpoint folder alone (SpeakModel,
// speak_model.h; TOFIX251 251.18).
//
// Trained here, through the Engine's own path (WAV files with their texts, the
// speech recipe, 20 steps), then spoken from the run's folder:
//   - durations from a column, one voice, Normalize Same, a Dropout after the
//     Length Regulator (speaking uses none);
//   - Align mode with the Monotonic Alignment and its prior, three speakers,
//     Normalize Per bin;
//   - durations from a column, no Normalize;
//   - Align mode with three speakers and the recordings' pitch (AddPitch): it
//     speaks with the pitch its own head predicts, and moved by semitones of the
//     speaker's own scale.
// For each: the Mel and every character's frames against the same model worked
// out here by hand from the checkpoint's weights, at several speeds; the sound
// against audio::MelToAudio of that Mel; and, with the recordings deleted, a
// fresh process of this program (no loaders, no catalog, no dataset) that
// writes the same WAV file, byte for byte.
//
// Against PyTorch (fixtures/speak_mel_pytorch.json from
// computation_truth/reference/generate_speak_mel_fixtures.py): a model with
// position table, speakers, two Transformer Encoders, a duration scale and Per
// bin statistics, from typed text to Mel. Frames exactly; the Mel within
// kMelTolerance, the largest |difference| over the largest |value|.
//
// Then every refusal of Load and Speak by its words, cancel and progress at
// each stage, a loaded set of the same name that must change nothing, the
// position tables' limits, durations or a pitch that are not numbers, durations
// too long, and a Mel that is not numbers. Runs on the device
// CYXWIZ_TEST_ARRAYFIRE_BACKEND asks for.

#include "audio_file_test_util.h"
#include "oracle/training_oracle_test.h"
#include "paired_speech_graph_test_util.h"
#include "speak_checkpoint_test_util.h"
#include "speaker_checkpoint_test_util.h"

#include "../src/core/audio_features.h"
#include "../src/core/audio_manifest.h"
#include "../src/core/audio_preparation.h"
#include "../src/core/data_registry.h"
#include "../src/core/executable_model.h"
#include "../src/core/fitted_step.h"
#include "../src/core/graph_compiler_dataset_hooks.h"
#include "../src/core/graph_run_identity.h"
#include "../src/core/media_training_recipe.h"
#include "../src/core/model_builder.h"
#include "../src/core/paired_speech_text.h"
#include "../src/core/pitch_statistics.h"
#include "../src/core/project_cache_dir.h"
#include "../src/core/speak_model.h"
#include "../src/core/test_executor.h"
#include "../src/core/training_checkpoint.h"
#include "../src/core/training_executor.h"
#include "../src/core/training_recipe.h"
#include "../src/gui/loaders/data_loader.h"
#include "shell_command_test_util.h"

#include <cyxwiz/audio_processing.h>
#include <cyxwiz/optimizer.h>

#include <arrayfire.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
namespace paired = cyxwiz::test::paired_graph;
using cyxwiz::SpeakModel;
using cyxwiz::SpeakOptions;
using cyxwiz::SpokenAudio;
using Entry = cyxwiz::DataRegistry::AudioDatasetEntry;
using json = nlohmann::json;
using cyxwiz::test::speak_checkpoint::kRate;
using cyxwiz::test::speak_checkpoint::kSpeakers;
using cyxwiz::test::speak_checkpoint::Made;
using T = gui::NodeType;

namespace {

int failures = 0;

void Check(bool condition, const std::string& message) {
    std::printf("  %s %s\n", condition ? "ok  " : "FAIL", message.c_str());
    std::fflush(stdout);
    if (!condition) ++failures;
}

std::string ThrownBy(const std::function<void()>& call) {
    try {
        call();
    } catch (const std::exception& e) {
        return e.what();
    }
    return {};
}

bool Has(const std::string& text, const std::string& part) { return text.find(part) != std::string::npos; }

// The Mel against PyTorch, relative to its largest value.
constexpr double kMelTolerance = 1e-5;
constexpr size_t kBins = 12;
const std::vector<std::string> kTexts = {"the cat",  "a dog",   "hello",   "ok then", "bird song", "sea",
                                         "go home",  "red",     "blue sky", "x y z",  "mind",      "fin",
                                         "low tide", "an owl",  "rain",    "quiet"};

// --- Graphs -------------------------------------------------------------

using paired::AddSpeaker;
using paired::InsertAfter;
using paired::NodeNamed;

void AddNormalize(paired::Graph& g, const paired::Params& params) {
    InsertAfter(g, NodeNamed(g, "Mel"), g.Add(T::Normalize, "Scale", params));
}

// --- Trained runs -------------------------------------------------------

size_t Samples(size_t row) { return 2000 + 500 * (row % 4); }

// Row r: speaker r % 3, a tone near that speaker's pitch, 2 % higher with each
// row, so that no speaker's pitch is one value. With `durations`, a durations
// column that shares the row's Mel frames between its characters.
Entry WriteSet(const fs::path& folder, bool speakers, bool durations) {
    cyxwiz::audio::AudioFeatureSpec mel;
    mel.sample_rate = kRate;
    mel.n_fft = 256;
    mel.hop_length = 128;
    fs::create_directories(folder / "wavs");
    std::ofstream out(folder / "metadata.csv", std::ios::binary);
    out << "file|text" << (speakers ? "|speaker" : "") << (durations ? "|durations" : "") << "\n";
    for (size_t r = 0; r < kTexts.size(); ++r) {
        const size_t speaker = r % kSpeakers.size();
        const std::string name = "wavs/r" + std::to_string(r) + ".wav";
        cyxwiz::test::WriteAudio(folder / name, cyxwiz::test::kWav, kRate,
                                 cyxwiz::test::Tone(Samples(r),
                                                    (250.0 + 450.0 * static_cast<double>(speaker)) *
                                                        (1.0 + 0.02 * static_cast<double>(r)),
                                                    kRate, 0.3));
        out << name << '|' << kTexts[r];
        if (speakers) out << '|' << kSpeakers[speaker];
        if (durations) {
            const int64_t frames = cyxwiz::audio::FrameCount(mel, static_cast<int64_t>(Samples(r)));
            const auto characters = static_cast<int64_t>(kTexts[r].size());
            std::vector<int32_t> d(kTexts[r].size(), static_cast<int32_t>(frames / characters));
            d.back() += static_cast<int32_t>(frames % characters);
            out << '|' << cyxwiz::SpeechDurationsText(d);
        }
        out << "\n";
    }
    out.close();
    Entry entry;
    entry.paired = true;
    entry.labeled_subdirs = false;
    entry.csv_path = folder / "metadata.csv";
    entry.folder_path = folder;
    entry.target_sr = kRate;
    entry.clip_mode = cyxwiz::AudioClipMode::Whole;
    entry.durations_mode = durations ? cyxwiz::AudioDurationsMode::Column : cyxwiz::AudioDurationsMode::Align;
    cyxwiz::LoadAudioManifest(entry);
    return entry;
}

// Trains `g` on `entry` for 20 steps, keeping its checkpoints and its graph in
// `run`; empty, or why it did not train.
std::string Train(const Entry& entry, paired::Graph& g, const fs::path& run) {
    for (auto& node : g.nodes)
        if (node.type == T::Adam) node.parameters["learning_rate"] = "0.02";
    cyxwiz::TrainingConfiguration config = paired::Compile(g);
    if (config.HasErrors()) return paired::ErrorsOf(config);
    config.model_seed = 7;
    config.dataloader_seed = 7;
    config.num_workers = 0;
    config.batch_size = 2;
    config.epochs = 5;
    config.early_stopping_patience = 0;
    config.checkpoint_dir = (run / "checkpoints").string();
    cyxwiz::test::PinTrainingDevice();
    const cyxwiz::TrainingRecipe recipe = cyxwiz::AudioTrainingRecipe(entry);
    if (!recipe) return recipe.error;
    std::string error;
    auto executor = recipe.make(config, config.batch_size, error);
    if (!executor) return error;
    executor->SetRunFolder(run);
    cyxwiz::RunIdentity identity;
    identity.run_id = "speak";
    identity.graph_json = paired::SavedGraphJson(g);
    executor->EnableResumeCheckpoints(identity, 1000, 2);
    int batches = 0;
    executor->Train(config.epochs, config.batch_size, [&](int, int, int, float, float) { ++batches; });
    const auto metrics = executor->GetMetrics();
    if (metrics.terminal_status != "completed") return metrics.terminal_status + ": " + metrics.terminal_reason;

    // Run Test on the same model, while its recordings are there: each loss by
    // its name, the total their sum, each times its weight.
    cyxwiz::TestExecutor tester(config, recipe.make_test);
    tester.SetTrainedRun(cyxwiz::TrainedRun{executor->GetConfig(), executor->GetLabelPolicy()});
    tester.SetModel(std::shared_ptr<cyxwiz::IExecutableModel>(executor->ReleaseModel()));
    tester.Test(config.batch_size);
    const auto tested = tester.GetMetrics();
    double total = 0.0;
    std::string listed;
    for (const auto& part : tested.loss_parts) {
        total += static_cast<double>(part.weight) * part.loss;
        listed += (listed.empty() ? "" : ", ") + part.label;
    }
    Check(tested.is_complete && config.losses.size() > 1 && tested.loss_parts.size() == config.losses.size() &&
              std::isfinite(tested.test_loss) && std::fabs(total - tested.test_loss) <= 1e-5 * tested.test_loss,
          "Run Test lists each of its " + std::to_string(config.losses.size()) + " losses (" + listed + ")");
    return {};
}

// --- The model worked out by hand ---------------------------------------

using Weights = std::map<std::string, std::vector<float>>;  // "Frames head.weight"

struct Stored {
    cyxwiz::TrainingCheckpointState state;
    Weights weights;
};

// A checkpoint's records and its weights by node name, read without SpeakModel.
Stored ReadStored(const fs::path& checkpoint, const paired::Graph& g) {
    Stored stored;
    std::string error;
    const auto view = cyxwiz::OpenChosenCheckpoint(checkpoint, error);
    if (!view) throw std::runtime_error("the checkpoint does not open: " + error);
    stored.state.identity = view->Identity();
    stored.state.preparation = view->Preparation();
    const auto config = cyxwiz::GraphCompiler{}.Compile(g.nodes, g.links, true, cyxwiz::GraphCompiler::Purpose::ModelImport);
    auto built = cyxwiz::BuildExecutableFromConfig(config);
    if (!built.ok() || !view->LoadModel(*built.model, error)) throw std::runtime_error("no model: " + error);
    for (const auto& [name, tensor] : built.model->GetParameters()) {
        const size_t dot = name.find('.');
        const size_t layer = std::stoul(name.substr(5, dot - 5));  // "layer3.weight"
        const float* data = tensor.ReadData<float>();
        stored.weights[config.layers.at(layer).name + name.substr(dot)] =
            std::vector<float>(data, data + tensor.NumElements());
    }
    return stored;
}

struct ByHand {
    std::vector<int32_t> frames;
    std::vector<double> mel;  // [frames, bins], Normalize undone
};

// Embedding (+ the speaker's) -> the duration head's max(1, round(e^p - 1) /
// speed)) frames of each character -> the frames head -> Normalize undone. With
// a pitch head: its value of each character, moved by `semitones` of the
// speaker's own scale (ln 2 / 12 over their std), through the Conv1D of 3 and
// added to the character before its frames are made.
ByHand WorkOut(const Stored& stored, const std::string& text, int speaker, double speed, double semitones = 0.0) {
    const auto& steps = stored.state.preparation.fitted_steps;
    const auto vocabulary = cyxwiz::CharacterVocabularyOf(*cyxwiz::FindFittedStep(steps, cyxwiz::kTextCharacters));
    const auto& w = stored.weights;
    constexpr size_t kWidth = 8;
    const auto linear = [&](const std::string& head, const std::vector<double>& x, size_t out) {
        double y = w.at(head + ".bias").at(out);
        for (size_t i = 0; i < kWidth; ++i) y += static_cast<double>(w.at(head + ".weight").at(out * kWidth + i)) * x[i];
        return y;
    };
    std::vector<double> mean(kBins, 0.0), deviation(kBins, 1.0);
    if (const auto& transform = stored.state.preparation.role_transform; transform && transform->normalize) {
        mean.assign(kBins, transform->norm_mean);
        deviation.assign(kBins, transform->norm_std);
        if (transform->statistics == "per_bin") {
            const auto bins = cyxwiz::AudioBinStatisticsOf(*cyxwiz::FindFittedStep(steps, cyxwiz::kAudioBinStatistics));
            mean = bins.mean;
            deviation = bins.std;
        }
    }
    ByHand out;
    std::vector<std::vector<double>> characters;
    std::vector<double> pitch;
    for (const char c : text) {
        const auto found = std::find(vocabulary.tokens.begin(), vocabulary.tokens.end(), std::string(1, c));
        const size_t id = found == vocabulary.tokens.end() ? 1 : static_cast<size_t>(found - vocabulary.tokens.begin());
        std::vector<double> x(kWidth);
        for (size_t i = 0; i < kWidth; ++i) {
            x[i] = w.at("Text embedding.weight").at(id * kWidth + i);
            if (speaker >= 0) x[i] += w.at("Speaker embedding.weight").at(static_cast<size_t>(speaker) * kWidth + i);
        }
        const auto frames =
            static_cast<int32_t>(std::max(1.0, std::round(std::expm1(linear("Duration head", x, 0)) / speed)));
        out.frames.push_back(frames);
        if (w.count("Pitch head.weight")) {
            const auto scale = cyxwiz::PitchStatisticsOf(*cyxwiz::FindFittedStep(steps, cyxwiz::kAudioPitchStatistics));
            pitch.push_back(linear("Pitch head", x, 0) + semitones * std::log(2.0) / 12.0 / scale.Of(speaker).std);
        }
        characters.push_back(std::move(x));
    }
    for (size_t i = 0; i < characters.size(); ++i) {
        std::vector<double>& x = characters[i];
        for (size_t d = 0; d < (pitch.empty() ? 0 : kWidth); ++d) {
            x[d] += w.at("Pitch conv.bias").at(d);
            for (size_t k = 0; k < 3; ++k)  // [filters, 1, 3]; nothing before the first and after the last
                if (i + k >= 1 && i + k - 1 < pitch.size())
                    x[d] += static_cast<double>(w.at("Pitch conv.weights").at(d * 3 + k)) * pitch[i + k - 1];
        }
        for (int32_t f = 0; f < out.frames[i]; ++f)
            for (size_t b = 0; b < kBins; ++b)
                out.mel.push_back(linear("Frames head", x, b) * deviation[b] + mean[b]);
    }
    return out;
}

double Off(const std::vector<float>& actual, const std::vector<double>& expected) {
    if (actual.size() != expected.size() || expected.empty()) return std::numeric_limits<double>::infinity();
    double worst = 0.0, largest = 0.0;
    for (size_t i = 0; i < expected.size(); ++i) {
        worst = std::max(worst, std::fabs(static_cast<double>(actual[i]) - expected[i]));
        largest = std::max(largest, std::fabs(expected[i]));
    }
    return std::isfinite(worst) ? worst / largest : std::numeric_limits<double>::infinity();
}

// MelToAudio of a Mel [frames, bins], beside the runner.
std::vector<float> SoundOf(const SpokenAudio& spoken, const cyxwiz::audio::AudioFeatureSpec& spec, const SpeakOptions& o) {
    const af::array mel(static_cast<dim_t>(spoken.bins), static_cast<dim_t>(spoken.frames), spoken.mel.data());
    cyxwiz::audio::MelToAudioOptions options;
    options.refine_steps = o.refine_steps;
    options.griffin_lim_steps = o.griffin_lim_steps;
    options.momentum = o.momentum;
    const af::array sound = cyxwiz::audio::MelToAudio(mel, spec, options);
    std::vector<float> host(static_cast<size_t>(sound.elements()));
    sound.host(host.data());
    return host;
}

std::string Bytes(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

bool WriteWav(const fs::path& path, const SpokenAudio& spoken) {
    return cyxwiz::AudioProcessing::WriteAudioFile(path, spoken.samples, spoken.sample_rate,
                                                   cyxwiz::WavFormat::Float32)
        .valid;
}

// --- A fresh process ----------------------------------------------------

fs::path this_program;

// This program again: --speak <run> <text> <speaker> <wav> [semitones]. It knows nothing
// but the folder.
int SpeakInChild(int argc, char** argv) {
    if (!cyxwiz::test::BeginTrainingOracleTest("test_speak_model --speak")) return 1;
    cyxwiz::SetGraphCompilerDatasetHooks({});
    cyxwiz::SetGraphDatasetCatalog({});
    try {
        const auto model = SpeakModel::Load(fs::path(argv[2]));
        SpeakOptions options;
        if (argc > 6) options.pitch_semitones = std::stof(argv[6]);
        return WriteWav(argv[5], model->Speak(argv[3], argv[4], options)) ? 0 : 1;
    } catch (const std::exception& e) {
        std::printf("the fresh process did not speak: %s\n", e.what());
        return 1;
    }
}

bool SpeakInFreshProcess(const fs::path& run, const std::string& text, const std::string& speaker, const fs::path& wav) {
    const std::string command = "\"" + this_program.string() + "\" --speak \"" + run.string() + "\" \"" + text + "\" \"" +
                          speaker + "\" \"" + wav.string() + "\"";
    std::fflush(stdout);
    return cyxwiz::test::RunShellCommand(command) == 0;
}

// --- The trained cases --------------------------------------------------

struct Case {
    std::string name;
    paired::Graph graph;
    bool speakers = false;
    bool durations = true;
    bool pitch = false;
};

void TestTrained(Case c, const fs::path& root) {
    std::cout << c.name << "\n";
    const fs::path data = root / c.name / "data", run = root / c.name / "run";
    const Entry entry = WriteSet(data, c.speakers, c.durations);
    cyxwiz::DataRegistry::Instance().RegisterAudioDataset("speech", entry);
    const std::string failed = Train(entry, c.graph, run);
    cyxwiz::DataRegistry::Instance().UnregisterAudioDataset("speech");
    Check(failed.empty(), "it trains " + failed);
    if (!failed.empty()) return;

    // Nothing but the run's folder from here on.
    std::error_code ec;
    fs::remove_all(data, ec);
    fs::remove_all(root / "project", ec);
    Check(!fs::exists(data), "the recordings are gone");

    const Stored stored = ReadStored(run, c.graph);
    const auto model = SpeakModel::Load(run);
    const auto& about = model->About();
    Check(about.speakers == (c.speakers ? kSpeakers : std::vector<std::string>{}) && about.mel.sample_rate == kRate &&
              about.mel.n_mels == static_cast<int>(kBins) && about.mel_output == "'Frames head'" && about.lowercase &&
              about.predicts_pitch == c.pitch &&
              std::find(about.characters.begin(), about.characters.end(), "t") != about.characters.end() &&
              std::none_of(about.characters.begin(), about.characters.end(),
                           [](const std::string& token) { return token.size() > 1; }),
          "it says its speakers, characters, Mel and whether it predicts a pitch");

    const std::string text = "the red cat";
    size_t compared = 0;
    double worst = 0.0;
    bool same_frames = true, stretched = false;
    size_t normal = 0;
    for (const double speed : {1.0, 2.0, 0.5}) {
        for (size_t s = 0; s < (c.speakers ? kSpeakers.size() : 1); ++s) {
            SpeakOptions options;
            options.speed = static_cast<float>(speed);
            options.griffin_lim_steps = 2;
            const SpokenAudio spoken = model->Speak(text, c.speakers ? kSpeakers[s] : "", options);
            const ByHand hand = WorkOut(stored, text, c.speakers ? static_cast<int>(s) : -1, speed);
            same_frames = same_frames && spoken.frames_per_character == hand.frames;
            worst = std::max(worst, Off(spoken.mel, hand.mel));
            compared += hand.mel.size();
            if (speed == 1.0 && s == 0) normal = spoken.frames;
            if (speed == 0.5 && s == 0) stretched = spoken.frames > normal;
        }
    }
    Check(same_frames, "every character's frames are the hand-worked model's at three speeds");
    Check(stretched, "half the speed lasts longer (" + std::to_string(normal) + " frames at speed 1)");
    Check(worst < 1e-5, "its Mel is the hand-worked model's, Normalize undone (" + std::to_string(compared) +
                            " values, off by " + std::to_string(worst * 1e6) + "e-6)");

    const SpokenAudio spoken = model->Speak(text, c.speakers ? "bob" : "");
    const SpokenAudio again = model->Speak(text, c.speakers ? "bob" : "");
    Check(!spoken.samples.empty() && spoken.sample_rate == kRate && !spoken.cancelled && spoken.unknown.empty() &&
              spoken.text == text && spoken.samples.size() == 128 * (spoken.frames - 1) &&
              spoken.samples == SoundOf(spoken, about.mel, {}),
          "the sound is MelToAudio of that Mel (" + std::to_string(spoken.samples.size()) + " samples)");
    Check(again.samples == spoken.samples && again.mel == spoken.mel, "spoken twice, it sounds the same");
    if (c.speakers)
        Check(model->Speak(text, "ann").mel != spoken.mel, "another speaker sounds another way");
    if (c.pitch) {
        double off = 0.0, moved = std::numeric_limits<double>::infinity();
        bool frames_kept = true;
        for (const float semitones : {4.0f, -7.0f, cyxwiz::kMaxPitchShift, -cyxwiz::kMaxPitchShift}) {
            for (size_t s = 0; s < kSpeakers.size(); ++s) {
                SpeakOptions options;
                options.griffin_lim_steps = 0;
                const SpokenAudio own = model->Speak(text, kSpeakers[s], options);
                options.pitch_semitones = semitones;
                const SpokenAudio shifted = model->Speak(text, kSpeakers[s], options);
                const ByHand hand = WorkOut(stored, text, static_cast<int>(s), 1.0, semitones);
                off = std::max(off, Off(shifted.mel, hand.mel));
                moved = std::min(moved, Off(own.mel, hand.mel));
                frames_kept = frames_kept && shifted.frames_per_character == own.frames_per_character;
            }
        }
        Check(off < 1e-5, "moved by semitones, its Mel is the hand-worked model's in each speaker's scale (off by " +
                              std::to_string(off * 1e6) + "e-6)");
        Check(moved > 1e-3, "which is another Mel than at its own pitch (" + std::to_string(moved) + ")");
        Check(frames_kept, "and no character lasts longer or shorter");
        const SpokenAudio back = model->Speak(text, "bob");
        Check(back.samples == spoken.samples, "at 0 again, it sounds as before the shift");
    }

    // The same words, typed another way; characters it never saw.
    const SpokenAudio typed = model->Speak("  The RED cat\n", c.speakers ? "bob" : "");
    Check(typed.text == text && typed.mel == spoken.mel, "the typed text goes through training's rules: '" + typed.text + "'");
    const SpokenAudio odd = model->Speak("c4t 4\xC3\xA9", c.speakers ? "bob" : "");
    const ByHand odd_hand = WorkOut(stored, std::string("c4t 4") + '\x01', c.speakers ? 1 : -1, 1.0);
    Check(odd.unknown == cyxwiz::SpeechUnknownCharacters{{"4", 2}, {"\xC3\xA9", 1}} &&
              odd.frames_per_character == odd_hand.frames && Off(odd.mel, odd_hand.mel) < 1e-5,
          "unknown characters are named and spoken as unknown, not skipped");

    const fs::path here = root / c.name / "here.wav", fresh = root / c.name / "fresh.wav";
    Check(WriteWav(here, spoken), "a WAV file is written");
    Check(SpeakInFreshProcess(run, text, c.speakers ? "bob" : "", fresh), "a fresh process speaks from the folder");
    const std::string a = Bytes(here), b = Bytes(fresh);
    Check(!a.empty() && a == b, "both WAV files hold the same " + std::to_string(a.size()) + " bytes");
}

// The voice model's shape, Conv1D blocks and Transformer Encoders on the
// characters and on the frames: a run with validation, Run Test (Train) and
// Speak from the run's folder. test_speech_conv_training holds its numbers
// against PyTorch.
void TestVoiceGraph(const fs::path& root) {
    std::cout << "voice\n";
    const fs::path data = root / "voice" / "data", run = root / "voice" / "run";
    paired::Graph graph = paired::VoiceGraph(kBins).g;
    AddNormalize(graph, {{"statistics", "per_bin"}});
    const Entry entry = WriteSet(data, true, false);
    cyxwiz::DataRegistry::Instance().RegisterAudioDataset("speech", entry);
    const std::string failed = Train(entry, graph, run);
    cyxwiz::DataRegistry::Instance().UnregisterAudioDataset("speech");
    Check(failed.empty(), "it trains " + failed);
    if (!failed.empty()) return;
    const auto model = SpeakModel::Load(run);
    const std::string text = "the red cat";
    const SpokenAudio spoken = model->Speak(text, "bob"), again = model->Speak(text, "bob");
    const auto& each = spoken.frames_per_character;
    Check(each.size() == text.size() && spoken.frames == static_cast<size_t>(std::accumulate(each.begin(), each.end(), 0)) &&
              spoken.mel.size() == spoken.frames * kBins && !spoken.samples.empty(),
          "it speaks by its predicted durations (" + std::to_string(spoken.frames) + " frames)");
    Check(again.mel == spoken.mel && again.samples == spoken.samples, "spoken twice, it sounds the same");
    // Shorter than the kernels of 3 and 5 (one character can give one frame,
    // which is too short for sound).
    Check(model->Speak("at", "ann").frames >= 2, "it speaks two characters");
}

// --- PyTorch ------------------------------------------------------------

std::vector<float> Floats(const json& values) { return values.get<std::vector<float>>(); }

void TestAgainstPyTorch(const fs::path& root) {
    std::cout << "a speech model against PyTorch\n";
    std::ifstream in(CYXWIZ_SPEAK_MEL_FIXTURE);
    const json fixture = json::parse(in);
    const auto text_of = [](const json& v) { return std::to_string(v.get<int>()); };
    paired::Graph g = paired::SpeechFramesGraph(fixture["width"], fixture["bins"]).g;
    g.Node(NodeNamed(g, "Mel")).parameters["scale"] = "log";
    g.Node(NodeNamed(g, "Regulator")).parameters["duration_scale"] = "1.25";
    const paired::Params encoder = {{"d_model", text_of(fixture["width"])}, {"num_heads", text_of(fixture["heads"])},
                                    {"dim_feedforward", text_of(fixture["feedforward"])}, {"dropout", "0.3"},
                                    {"ffn_dropout", "0.3"}};
    const int text = NodeNamed(g, "Text embedding");
    g.Node(text).parameters["num_embeddings"] = std::to_string(fixture["tokens"].size());
    const int text_encoder = g.Add(T::TransformerEncoder, "Text encoder", encoder);
    InsertAfter(g, text, text_encoder);
    const int positions = g.Add(T::PositionalEncoding, "Positions",
                                {{"d_model", text_of(fixture["width"])}, {"encoding_type", "learned"},
                                 {"max_sequence_length", text_of(fixture["positions"])}});
    InsertAfter(g, text, positions);
    AddSpeaker(g, positions);
    InsertAfter(g, NodeNamed(g, "Regulator"), g.Add(T::TransformerEncoder, "Frame encoder", encoder));
    AddNormalize(g, {{"statistics", "per_bin"}});

    Made made(g, fixture["tokens"].get<std::vector<std::string>>());
    made.state.preparation.role_transform->normalize = true;
    made.state.preparation.role_transform->statistics = "per_bin";
    cyxwiz::AudioBinStatistics bins;
    bins.mean = fixture["mean"].get<std::vector<double>>();
    bins.std = fixture["std"].get<std::vector<double>>();
    bins.frames = 100;
    made.state.preparation.fitted_steps.push_back(cyxwiz::AudioBinStatisticsStep(bins, "Scale", 8));
    size_t given = 0;
    made.weights = [&](std::map<std::string, cyxwiz::Tensor>& all) {
        for (const auto& [node, parameters] : fixture["weights"].items())
            for (const auto& [name, value] : parameters.items()) {
                cyxwiz::Tensor& t = all.at(node + "." + name);
                const auto shape = value["shape"].get<std::vector<size_t>>();
                if (t.Shape() != shape) throw std::runtime_error(node + "." + name + " has another shape");
                t = cyxwiz::Tensor(shape, Floats(value["values"]).data());
                ++given;
            }
        if (given != all.size()) throw std::runtime_error("a weight is not in the fixture");
    };
    const auto model = SpeakModel::Load(made.Save(root));
    for (const auto& c : fixture["cases"]) {
        SpeakOptions options;
        options.speed = c["speed"];
        options.griffin_lim_steps = 1;
        const SpokenAudio spoken = model->Speak(c["text"], c["speaker"], options);
        const double off = Off(spoken.mel, c["mel"]["values"].get<std::vector<double>>());
        char line[160];
        std::snprintf(line, sizeof(line), "%s: %zu frames, the Mel off by %.2e (tolerance %.0e)",
                      c["name"].get<std::string>().c_str(), spoken.frames, off, kMelTolerance);
        Check(spoken.frames_per_character == c["frames"].get<std::vector<int32_t>>() && off < kMelTolerance, line);
    }
}

// --- Refusals -----------------------------------------------------------

void Refused(const std::string& what, const std::string& why, const std::vector<std::string>& words) {
    bool all = !why.empty();
    for (const std::string& word : words) all = all && Has(why, word);
    Check(all, what + ": " + (why.empty() ? "not refused" : why));
}

void RefusedLoad(const std::string& what, const fs::path& checkpoint, const std::vector<std::string>& words) {
    Refused(what, ThrownBy([&] { SpeakModel::Load(checkpoint); }), words);
}

paired::Graph Frames() { return paired::SpeechFramesGraph(8, kBins).g; }

void TestLoadRefusals(const fs::path& root) {
    std::cout << "what Load refuses\n";
    Check(ThrownBy([&] { SpeakModel::Load(Made(Frames()).Save(root)); }).empty(), "the plain checkpoint loads");
    RefusedLoad("no path", {}, {"Checkpoint path is empty"});
    RefusedLoad("no folder", root / "nowhere", {"Checkpoint directory was not found", "nowhere"});
    fs::create_directories(root / "empty");
    RefusedLoad("not a checkpoint", root / "empty", {"Select a checkpoint folder"});

    const auto refused = [&](const std::string& what, Made made, const std::vector<std::string>& words) {
        RefusedLoad(what, made.Save(root), words);
    };
    {
        Made made(Frames());
        made.state.identity.graph_json.clear();
        refused("no graph kept", made, {"does not hold the graph", "Train again"});
    }
    {
        paired::Graph rows;
        const int data = rows.Add(T::DataInput, "Rows", {{"dataset_name", "rows"}, {"shape", "[8]"}});
        const int split = rows.Add(T::DataSplit, "Split");
        const int loader = rows.Add(T::DataLoader, "Loader");
        const int dense = rows.Add(T::Dense, "Dense", {{"units", "3"}});
        rows.loss = rows.Add(T::MSELoss, "Loss");
        const int adam = rows.Add(T::Adam, "Adam");
        rows.Link(data, split);
        rows.Link(split, loader);
        rows.Link(loader, dense, 0, 0);
        rows.Link(dense, rows.loss, 0, 0);
        rows.Link(loader, rows.loss, 1, 1);
        rows.Link(rows.loss, adam);
        Made made(Frames());
        made.g = rows;
        made.state.identity.graph_json = paired::SavedGraphJson(rows);
        refused("not speech", made, {"was not trained on speech"});
    }
    // Its graph does not even compile here: the people it was trained on are not loaded.
    namespace people = cyxwiz::test::speaker_checkpoint;
    RefusedLoad("a speaker model", people::Made(people::SpeakerGraph("voices", people::EveryPair())).Save(root),
                {"This model cannot speak: it was not trained on speech"});
    {
        Made made(Frames());
        made.state.preparation.audio.reset();
        refused("no audio record", made, {"does not record how recordings became its features", "train again"});
    }
    {
        Made made(Frames());
        made.state.preparation.audio->spec.dsp_version += 1;
        refused("another version", made, {"computes audio features by version", "the model trained with version"});
    }
    for (const auto& [feature, word] : {std::pair{cyxwiz::AudioFeatureType::Spectrogram, "Spectrogram"},
                                        std::pair{cyxwiz::AudioFeatureType::MFCC, "MFCC"},
                                        std::pair{cyxwiz::AudioFeatureType::None, "raw waveform"}}) {
        Made made(Frames());
        made.state.preparation.audio->feature = feature;
        refused(std::string("trained on ") + word, made, {word, "only a Mel Spectrogram is turned back into sound"});
    }
    {
        Made made(Frames());
        made.state.preparation.audio->deltas = cyxwiz::AudioDeltas::Delta;
        refused("deltas", made, {"adds deltas", "Set its Deltas to none"});
    }
    {
        Made made(Frames());
        made.state.preparation.audio->spec.center = false;
        refused("a Mel that does not go back", made, {"Mel Spectrogram settings do not go back to sound", "center"});
    }
    refused("no Predicted durations", Made(paired::SpeechFramesGraph(8, kBins, false).g),
            {"Length Regulator 'Regulator' has no Predicted durations", "Wire a duration head"});
    {
        // A second loss on the recordings, from the regulator through a head
        // of its own.
        paired::Graph two = Frames();
        const int head = two.Add(T::TimeDistributed, "Second head", {{"units", std::to_string(kBins)}});
        const int loss = two.Add(T::MSELoss, "Second loss");
        two.Link(NodeNamed(two, "Regulator"), head);
        two.Link(head, loss, 0, 0);
        two.Link(NodeNamed(two, "Mel"), loss, 0, 1);
        two.Link(loss, NodeNamed(two, "Adam"));
        refused("two Mel outputs", Made(two),
                {"2 of its outputs", "'Frames head' (loss 'Loss')", "'Second head' (loss 'Second loss')",
                 "Add a Mel to Audio node on the one to hear"});
    }
    {
        // Each character's length, embedded beside its text: the set's own
        // in column mode, the aligner's search on the recording in Align mode.
        const auto counted = [](paired::Graph graph, int node, size_t pin) {
            const int length = graph.Add(T::Embedding, "Length embedding", {{"num_embeddings", "64"}, {"embedding_dim", "8"}});
            const int sum = graph.Add(T::Add, "Join");
            // Into the regulator alone: the aligner's means come before it.
            for (auto& link : graph.links)
                if (graph.Node(link.to_node).type == T::LengthRegulator && graph.Node(link.from_node).name == "Text embedding") {
                    link.from_node = sum;
                    link.from_pin = graph.Node(sum).outputs.at(0).id;
                }
            graph.Link(NodeNamed(graph, "Text embedding"), sum, 0, 0);
            graph.Link(node, length, pin);
            graph.Link(length, sum, 0, 1);
            return graph;
        };
        const paired::Graph column = Frames();
        refused("a Mel made from the set's durations", Made(counted(column, column.loader, 3)),
                {"'Length embedding' reads the durations", "Lead only the text and the speaker"});
        const paired::Graph aligned = paired::AlignerGraph(kBins).g;
        refused("a Mel made from the recording", Made(counted(aligned, NodeNamed(aligned, "Aligner"), 0)),
                {"'Aligner' reads the recording", "Lead only the text and the speaker"});
    }
    {
        Made made(Frames());
        made.state.preparation.role_transform->normalize = true;
        made.state.preparation.role_transform->statistics = "per_clip";
        refused("Normalize Per clip", made, {cyxwiz::kSpeechPerClipRefusal});
        made.state.preparation.role_transform->statistics = "per_bin";
        refused("Per bin without its statistics", made, {"(Per bin) were not kept with it: train again"});
        cyxwiz::AudioBinStatistics bins;
        bins.mean.assign(5, 0.0);
        bins.std.assign(5, 1.0);
        made.state.preparation.fitted_steps.push_back(cyxwiz::AudioBinStatisticsStep(bins, "Scale", 8));
        refused("Per bin of another width", made, {"statistics for 5 bins", "its Mel has 12"});
        made.state.preparation.role_transform->statistics = "imagenet";
        refused("another Normalize", made, {"(imagenet) cannot be undone"});
    }
    {
        Made made(Frames());
        made.Drop(cyxwiz::kTextCharacters);
        refused("no vocabulary", made, {"character vocabulary was not kept with it: train again"});
    }
    {
        paired::Graph voices = Frames();
        AddSpeaker(voices, NodeNamed(voices, "Text embedding"));
        Made made(voices);
        made.Drop(cyxwiz::kCategoryValues);
        refused("no list of speakers", made, {"names of the model's speakers were not kept with it: train again"});
    }
    {
        // The speaker on two pins, each read by a branch of its own.
        paired::Graph twice = Frames();
        AddSpeaker(twice, NodeNamed(twice, "Text embedding"));
        std::vector<cyxwiz::DataPin> pins;
        std::string error;
        cyxwiz::ParsePins(twice.Node(twice.loader).parameters.at(cyxwiz::kPinsParameter), pins, error);
        cyxwiz::DataPin voice;
        voice.name = "voice";
        voice.type = cyxwiz::kCategoryType;
        voice.columns = pins.at(1).columns;
        ::gui::ApplyPinsChange(twice.Node(twice.loader), cyxwiz::AddPin(pins, voice), twice.nodes, twice.links, twice.next_pin);
        const int row = NodeNamed(twice, "Speaker row");
        const int again = twice.Add(T::Embedding, "Voice embedding", {{"num_embeddings", "3"}, {"embedding_dim", "8"}});
        const int voice_row = twice.Add(T::Unsqueeze, "Voice row", {{"dim", "0"}});
        const int sum = twice.Add(T::Add, "Both");
        InsertAfter(twice, row, sum);
        twice.Field("voice", again);
        twice.Link(again, voice_row);
        twice.Link(voice_row, sum, 0, 1);
        refused("the speaker on two pins", Made(twice), {"'Voice embedding' reads the part 'voice'", "Lead only the text and the speaker"});
    }
    {
        // A decoder that reads each character's pitch, and no head to predict it.
        paired::Graph pitched = Frames();
        paired::AddPitch(pitched, NodeNamed(pitched, "Regulator"), 8, {}, false);
        refused("a pitch without a head", Made(pitched),
                {"Duration Average 'Pitch average' has no Predicted", "Wire a pitch head", "MSE Loss", "train again"});
        paired::Graph headed = Frames();
        paired::AddPitch(headed, NodeNamed(headed, "Regulator"));
        Made made(headed);
        Check(ThrownBy([&] { SpeakModel::Load(made.Save(root)); }).empty(), "with a head it loads");
        made.Drop(cyxwiz::kAudioPitchStatistics);
        refused("no pitch scale", made, {"scale of the pitch", "was not kept with it: train again"});
    }
    {
        Made made(Frames());
        made.state.identity.graph_json = paired::SavedGraphJson(paired::SpeechFramesGraph(6, kBins).g);
        const std::string why = ThrownBy([&] { SpeakModel::Load(made.Save(root)); });
        Check(!why.empty(), "weights of another graph: " + why);
    }
    for (int allowed = 0; allowed < 4; ++allowed) {
        int asked = 0;
        const fs::path checkpoint = Made(Frames()).Save(root);
        const std::string why =
            ThrownBy([&] { SpeakModel::Load(checkpoint, [&] { return asked++ >= allowed; }); });
        Check(why == "Loading was cancelled", "loading stops at question " + std::to_string(allowed + 1) + ": " + why);
    }
}

void TestSpeakRefusals(const fs::path& root) {
    std::cout << "what Speak refuses\n";
    const auto refused = [&](const std::string& what, SpeakModel& model, const std::string& text,
                             const std::string& speaker, const SpeakOptions& options,
                             const std::vector<std::string>& words) {
        Refused(what, ThrownBy([&] { model.Speak(text, speaker, options); }), words);
    };
    Made plain(Frames());
    plain.Fill("Duration head.weight", 0.0f);
    plain.Fill("Duration head.bias", static_cast<float>(std::log(5.0)));  // 4 frames a character
    const auto one = SpeakModel::Load(plain.Save(root));
    Check(one->Speak("cat", "").frames == 12, "4 frames a character");
    refused("no text", *one, "", "", {}, {"no text to speak"});
    refused("only spaces", *one, " \t\n", "", {}, {"no text to speak"});
    refused("text that is not UTF-8", *one, "ca\xFF", "", {}, {"not valid UTF-8"});
    refused("a speaker for a model without", *one, "cat", "ann", {}, {"reads no speaker", "'ann'"});
    SpeakOptions options;
    options.speed = 0.2f;
    refused("too slow", *one, "cat", "", options, {"speed must be from 0.25 to 4", "0.2"});
    options.speed = 4.5f;
    refused("too fast", *one, "cat", "", options, {"speed must be from 0.25 to 4", "4.5"});
    options.speed = std::numeric_limits<float>::quiet_NaN();
    refused("no speed", *one, "cat", "", options, {"speed must be from"});
    options = {};
    options.griffin_lim_steps = -1;
    refused("steps below 0", *one, "cat", "", options, {"Griffin-Lim steps must be 0 or more"});
    options = {};
    options.refine_steps = -1;
    refused("refinement below 0", *one, "cat", "", options, {"refinement steps must be 0 or more"});
    options = {};
    options.momentum = 1.0f;
    refused("momentum 1", *one, "cat", "", options, {"momentum must be 0 or more and below 1"});
    options = {};
    options.pitch_semitones = 2.0f;
    refused("a pitch shift for a model without a pitch", *one, "cat", "", options,
            {"predicts no pitch", "by 2 semitones", "Leave the pitch shift at 0"});
    options = {};
    options.speed = 4.0f;
    refused("one frame", *one, "c", "", options, {"only 1 frame", "too short to become sound"});

    // 60 seconds at 8000 Hz and a hop of 128: 3751 frames, 480000 samples.
    Check(one->About().max_frames == 3751, "at most " + std::to_string(one->About().max_frames) + " frames at once");
    const SpokenAudio longest = one->Speak(std::string(937, 'a'), "", {1.0f, 0, 0.99f, 0});
    Check(longest.frames == 3748 && longest.samples.size() == 128 * 3747, "just under 60 seconds is spoken");
    refused("past 60 seconds", *one, std::string(938, 'a'), "", {},
            {"more than 3751 frames", "Length Regulator 'Regulator'", "60 seconds of sound", "shorter text"});
    refused("more characters than frames", *one, std::string(4000, 'a'), "", {},
            {"4000 characters", "at most 3751", "60 seconds of sound"});
    Check(one->Speak("cat", "").frames == 12, "and it still speaks after a refusal");

    paired::Graph voices = Frames();
    AddSpeaker(voices, NodeNamed(voices, "Text embedding"));
    voices.Node(NodeNamed(voices, "Regulator")).parameters["duration_scale"] = "2";
    const auto three = SpeakModel::Load(Made(voices).Save(root));
    refused("no speaker chosen", *three, "cat", "", {}, {"Choose a speaker", "'ann', 'bob', 'cid'"});
    refused("an unknown speaker", *three, "cat", "dan", {}, {"not trained on a speaker 'dan'", "'ann', 'bob', 'cid'"});
    options = {};
    options.speed = 0.4f;
    refused("too slow for a duration scale of 2", *three, "cat", "ann", options, {"speed must be from 0.5 to 4"});
    Made alone_made(voices);
    for (auto& step : alone_made.state.preparation.fitted_steps)
        if (step.kind == cyxwiz::kCategoryValues) step.text["values"] = {"ann"};
    const auto alone = SpeakModel::Load(alone_made.Save(root));
    Check(alone->Speak("cat", "").mel == alone->Speak("cat", "ann").mel, "one speaker needs no choice");

    for (const auto& [value, what] : {std::pair{std::numeric_limits<float>::quiet_NaN(), "NaN"},
                                      std::pair{-std::numeric_limits<float>::infinity(), "minus infinity"}}) {
        Made broken = plain;
        broken.Fill("Duration head.bias", value);
        refused(std::string("durations of ") + what, *SpeakModel::Load(broken.Save(root)), "cat", "", {},
                {"durations that are not finite numbers", "Length Regulator 'Regulator'", "earlier checkpoint"});
    }
    {
        Made broken = plain;
        broken.Fill("Duration head.bias", 90.0f);  // e^90 is no float
        refused("durations past any float", *SpeakModel::Load(broken.Save(root)), "cat", "", {}, {"more than 3751 frames"});
        Made deaf = plain;
        deaf.Fill("Frames head.bias", std::numeric_limits<float>::quiet_NaN());
        refused("a Mel of NaN", *SpeakModel::Load(deaf.Save(root)), "cat", "", {},
                {"The Mel from 'Frames head'", "not finite numbers"});
        Made loud = plain;
        loud.Fill("Frames head.bias", 1000.0f);  // 10^100
        Check(!ThrownBy([&] { SpeakModel::Load(loud.Save(root))->Speak("cat", ""); }).empty(),
              "a Mel too loud for a float is refused");
    }

    {
        paired::Graph pitched = Frames();
        paired::AddPitch(pitched, NodeNamed(pitched, "Regulator"));
        const Made made(pitched);
        const auto sings = SpeakModel::Load(made.Save(root));
        for (const auto& [value, what] : {std::pair{12.5f, "12.5"}, std::pair{-13.0f, "-13"},
                                          std::pair{std::numeric_limits<float>::quiet_NaN(), "nan"},
                                          std::pair{std::numeric_limits<float>::infinity(), "inf"}}) {
            options = {};
            options.pitch_semitones = value;
            refused(std::string("a pitch shift of ") + what, *sings, "cat", "", options,
                    {"pitch shift must be from -12 to 12 semitones", what});
        }
        Made broken = made;
        broken.Fill("Pitch head.bias", std::numeric_limits<float>::quiet_NaN());
        refused("a pitch of NaN", *SpeakModel::Load(broken.Save(root)), "cat", "", {},
                {"pitch values that are not finite numbers", "Duration Average 'Pitch average'", "earlier checkpoint"});
    }

    // Position tables: 5 characters, and 20 frames.
    const auto with_table = [&](const std::string& after, const std::string& length) {
        Made made = plain;
        InsertAfter(made.g, NodeNamed(made.g, after),
                    made.g.Add(T::PositionalEncoding, "Table", {{"d_model", "8"}, {"max_sequence_length", length}}));
        made.state.identity.graph_json = paired::SavedGraphJson(made.g);
        return SpeakModel::Load(made.Save(root));
    };
    const auto short_text = with_table("Text embedding", "5");
    Check(short_text->About().max_characters == 5 && short_text->Speak("a cat", "").frames == 20, "5 characters fit");
    refused("a position table too short for the text", *short_text, "bat cat", "", {},
            {"7 characters", "at most 5", "position table of 'Table'", "Max Sequence Length"});
    const auto short_frames = with_table("Regulator", "20");
    Check(short_frames->About().max_frames == 20 && short_frames->Speak("a cat", "").frames == 20, "20 frames fit");
    refused("a position table too short for the frames", *short_frames, "a catt", "", {},
            {"more than 20 frames", "position table of 'Table'", "Speak a shorter text"});
}

// --- Cancel, progress and what is loaded beside it ----------------------

void TestCancelAndProgress(const fs::path& root) {
    std::cout << "cancel and progress\n";
    const auto model = SpeakModel::Load(Made(Frames()).Save(root));
    SpeakOptions options;
    options.griffin_lim_steps = 6;
    std::vector<std::string> seen;
    const SpokenAudio whole = model->Speak("a cat", "", options, {}, [&](const std::string& stage, int step, int steps) {
        seen.push_back(stage + " " + std::to_string(step) + "/" + std::to_string(steps));
    });
    const std::vector<std::string> expected = {
        "Making the Mel 0/1",           "Turning the Mel into sound 0/6", "Turning the Mel into sound 0/6",
        "Turning the Mel into sound 1/6", "Turning the Mel into sound 2/6", "Turning the Mel into sound 3/6",
        "Turning the Mel into sound 4/6", "Turning the Mel into sound 5/6", "Turning the Mel into sound 6/6"};
    Check(seen == expected, "each stage and each Griffin-Lim step is told");
    Check(whole.samples == model->Speak("a cat", "", options).samples, "and telling changes no sample");

    // The questions: after the text, after the Mel, before each of 6 steps.
    for (int allowed = 0; allowed < 8; ++allowed) {
        int asked = 0, told = -1;
        const SpokenAudio stopped = model->Speak(
            "a cat", "", options, [&] { return asked++ >= allowed; },
            [&](const std::string& stage, int step, int) {
                if (Has(stage, "sound")) told = step;
            });
        Check(stopped.cancelled && stopped.samples.empty() && asked == allowed + 1 && told <= std::max(-1, allowed - 2),
              "stopped at question " + std::to_string(allowed + 1) + ", no sound");
    }
    const SpokenAudio after = model->Speak("a cat", "", options, [] { return false; });
    Check(!after.cancelled && after.samples == whole.samples, "and it speaks the same after being stopped");
}

void TestLoadedSetOfTheSameName(const fs::path& root) {
    std::cout << "a set loaded under the model's dataset name\n";
    paired::Graph voices = Frames();
    AddSpeaker(voices, NodeNamed(voices, "Text embedding"));
    voices.Node(NodeNamed(voices, "Text embedding")).parameters["num_embeddings"] = "9";
    const fs::path checkpoint = Made(voices).Save(root);
    const std::vector<float> before = SpeakModel::Load(checkpoint)->Speak("a cat", "bob").samples;
    // No speakers, and more characters than this model's Embedding has rows.
    cyxwiz::DataRegistry::Instance().RegisterAudioDataset("speech", WriteSet(root / "other", false, true));
    Check(paired::Compile(voices).HasErrors(), "the set does not fit the model's graph");
    std::vector<float> beside;
    const std::string why = ThrownBy([&] { beside = SpeakModel::Load(checkpoint)->Speak("a cat", "bob").samples; });
    cyxwiz::DataRegistry::Instance().UnregisterAudioDataset("speech");
    Check(why.empty() && beside == before, "and the model speaks the same beside it " + why);
}

// --- The Mel to Audio node ----------------------------------------------

void TestMelToAudioNode(const fs::path& root) {
    std::cout << "the Mel to Audio node\n";
    // Two heads trained against the recordings, each with a level of its own.
    paired::Graph two = Frames();
    const int head = two.Add(T::TimeDistributed, "Second head", {{"units", std::to_string(kBins)}});
    const int loss = two.Add(T::MSELoss, "Second loss");
    two.Link(NodeNamed(two, "Regulator"), head);
    two.Link(head, loss, 0, 0);
    two.Link(NodeNamed(two, "Mel"), loss, 0, 1);
    two.Link(loss, NodeNamed(two, "Adam"));
    const auto heard = [&](const std::string& from) {
        paired::Graph g = two;
        g.Link(NodeNamed(g, from), g.Add(T::MelToAudio, "Speech", {{"griffin_lim_steps", "3"}, {"momentum", "0.5"}, {"refine_steps", "7"}}));
        Made made(g);
        for (const auto& [name, level] : {std::pair{"Frames head", -10.0f}, std::pair{"Second head", -20.0f}}) {
            made.Fill(std::string(name) + ".weight", 0.0f);
            made.Fill(std::string(name) + ".bias", level);
        }
        return SpeakModel::Load(made.Save(root));
    };
    for (const auto& [name, level] : {std::pair{"Frames head", -10.0f}, std::pair{"Second head", -20.0f}}) {
        std::unique_ptr<SpeakModel> model;
        const std::string why = ThrownBy([&] { model = heard(name); });
        Check(why.empty(), std::string("with two outputs, the node says to hear '") + name + "' " + why);
        if (!model) continue;
        const SpokenAudio spoken = model->Speak("cat", "", model->About().start);
        Check(model->About().mel_output == "'" + std::string(name) + "'" && !spoken.mel.empty() &&
                  std::all_of(spoken.mel.begin(), spoken.mel.end(), [&](float v) { return std::fabs(v - level) < 1e-4f; }),
              "and that one's Mel is spoken: " + model->About().mel_output);
        const SpeakOptions& start = model->About().start;
        Check(start.griffin_lim_steps == 3 && start.momentum == 0.5f && start.refine_steps == 7 && start.speed == 1.0f,
              "its settings are where Speak starts from");
        SpeakOptions same;
        same.griffin_lim_steps = 3;
        same.momentum = 0.5f;
        same.refine_steps = 7;
        Check(spoken.samples == SoundOf(spoken, model->About().mel, same), "and they make the sound");
    }
    {
        const auto old = SpeakModel::Load(Made(Frames()).Save(root));
        const SpeakOptions& start = old->About().start;
        Check(start.griffin_lim_steps == 32 && start.momentum == 0.99f && start.refine_steps == 50 &&
                  old->About().mel_output == "'Frames head'",
              "a checkpoint without the node speaks, from the defaults");
    }

    // Trained with the node and without it, on the same recordings.
    const Entry entry = WriteSet(root / "node" / "data", false, true);
    cyxwiz::DataRegistry::Instance().RegisterAudioDataset("speech", entry);
    paired::Graph without = Frames(), with = Frames();
    with.Link(NodeNamed(with, "Frames head"), with.Add(T::MelToAudio, "Speech", {{"griffin_lim_steps", "4"}}));
    // Kept in the middle of the graph, where a plan that saw it would change.
    std::rotate(with.nodes.begin() + 4, with.nodes.end() - 1, with.nodes.end());
    const std::string first = Train(entry, without, root / "node" / "without");
    const std::string second = Train(entry, with, root / "node" / "with");
    cyxwiz::DataRegistry::Instance().UnregisterAudioDataset("speech");
    Check(first.empty() && second.empty(), "both train " + first + second);
    if (!first.empty() || !second.empty()) return;
    const Weights a = ReadStored(root / "node" / "without", without).weights;
    const Weights b = ReadStored(root / "node" / "with", with).weights;
    size_t values = 0;
    for (const auto& [name, w] : a) values += w.size();
    Check(!a.empty() && a == b, "bit for bit the same " + std::to_string(values) + " weights with and without it");
    Check(cyxwiz::TrainingGraphFingerprint(with.nodes, with.links) ==
              cyxwiz::TrainingGraphFingerprint(without.nodes, without.links),
          "and the same graph to resume");
    Check(cyxwiz::GraphCompiler{}.Compile(with.nodes, with.links, true).mel_to_audio.size() == 1, "the node is compiled");
    const auto plain = SpeakModel::Load(root / "node" / "without");
    const auto named = SpeakModel::Load(root / "node" / "with");
    SpeakOptions options = named->About().start;
    Check(options.griffin_lim_steps == 4 &&
              plain->Speak("the red cat", "", options).samples == named->Speak("the red cat", "", options).samples,
          "the saved graph keeps the node, and both speak the same");
}

void TimeSpeaking(const fs::path& root) {
    Made made(Frames());
    made.Fill("Duration head.weight", 0.0f);
    made.Fill("Duration head.bias", static_cast<float>(std::log(6.0)));
    const auto model = SpeakModel::Load(made.Save(root));
    const std::string text = "a cat bat at a cab";
    model->Speak(text, "");  // the kernels are made once
    const auto start = std::chrono::steady_clock::now();
    const SpokenAudio spoken = model->Speak(text, "");
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    std::printf("time: %.2f s of sound (%zu characters, %zu frames) spoken in %.0f ms\n",
                static_cast<double>(spoken.samples.size()) / spoken.sample_rate, text.size(), spoken.frames, ms);
}

}  // namespace

int main(int argc, char** argv) {
    if ((argc == 6 || argc == 7) && std::string(argv[1]) == "--speak") return SpeakInChild(argc, argv);
    if (!cyxwiz::test::BeginTrainingOracleTest("test_speak_model")) return 1;
    this_program = fs::absolute(argv[0]);
#ifdef _WIN32
    if (!this_program.has_extension()) this_program += ".exe";
#endif
    const auto start = std::chrono::steady_clock::now();
    const fs::path root =
        fs::temp_directory_path() / ("cyxwiz_speak_model_" + std::to_string(start.time_since_epoch().count()));
    fs::create_directories(root);
    cyxwiz::SetProjectCacheRoot(root / "project");
    (void)cyxwiz::loaders::All();  // the loaders install the compiler's dataset hooks
    try {
        Case column{"column", Frames()};
        AddNormalize(column.graph, {{"statistics", "same"}, {"mean", "-30"}, {"std", "20"}});
        InsertAfter(column.graph, NodeNamed(column.graph, "Regulator"),
                    column.graph.Add(T::Dropout, "Dropout", {{"rate", "0.5"}}));
        TestTrained(std::move(column), root);

        Case align{"align", paired::AlignerGraph(kBins).g, true, false};
        AddNormalize(align.graph, {{"statistics", "per_bin"}});
        AddSpeaker(align.graph, NodeNamed(align.graph, "Text embedding"));
        TestTrained(std::move(align), root);

        TestTrained({"no_normalize", Frames()}, root);

        paired::Aligner aligned = paired::AlignerGraph(kBins);
        paired::AddPitch(aligned.g, aligned.decoder, 8, {{"fmin", "200"}, {"fmax", "1600"}});
        Case pitch{"pitch", std::move(aligned.g), true, false, true};
        AddNormalize(pitch.graph, {{"statistics", "per_bin"}});
        AddSpeaker(pitch.graph, NodeNamed(pitch.graph, "Text embedding"));
        TestTrained(std::move(pitch), root);

        TestVoiceGraph(root);
        TestAgainstPyTorch(root);
        TestMelToAudioNode(root);
        TestLoadRefusals(root);
        TestSpeakRefusals(root);
        TestCancelAndProgress(root);
        TestLoadedSetOfTheSameName(root);
        TimeSpeaking(root);
    } catch (const std::exception& e) {
        Check(false, std::string("threw: ") + e.what());
    }
    const std::string device = cyxwiz::test::TrainingDeviceProblem();
    Check(device.empty(), "every run stayed on the test device " + device);
    cyxwiz::SetProjectCacheRoot({});
    std::error_code ec;
    fs::remove_all(root, ec);
    const auto ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start).count();
    std::printf("test_speak_model: %lld ms\n", static_cast<long long>(ms));
    std::cout << (failures ? "FAILED: " + std::to_string(failures) + " checks\n" : std::string("all checks passed\n"));
    return failures ? 1 : 0;
}
