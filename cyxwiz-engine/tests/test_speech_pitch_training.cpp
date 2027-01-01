// The recordings' pitch in a run, through the Engine's own path: WAV files, the
// prepared sets, the split, the speech batches, the graph (TOFIX251 251.20b).
//
//   - The tiny speech corpus (examples/datasets/tiny_speech), whose sounds have
//     known pitches: the committed graph with Pitch and Duration Average added.
//     Each vowel's value, as the model reads it, is its generator's pitch for
//     each of the three speakers; a space and the hiss `s` have none; the same
//     vowel of the low and the middle speaker gets nearly the same value, though
//     their pitches are 1.25 apart. Not held: `l`, `m` and `n`, which from about
//     950 Hz have too few samples a period at 8 kHz and are often given an
//     octave or more low, and `f`, a hiss narrow enough to pass for a voice at
//     times.
//   - A corpus made here, one voice near 220 Hz that says each word up to 5
//     semitones higher or lower, which its text does not tell. The same small
//     model without pitch and with it, 30 epochs each: with it the held-out Mel
//     loss is under 0.75 of the other's and its low bins' detail over 1.25 times
//     (a PyTorch model of these layers on such a corpus: 0.60 to 0.62, and 1.4 to
//     1.5, over three seeds).
//   - There, 4 epochs straight and stopped inside epoch 3 then resumed end the
//     same, bit for bit on the CPU, and the checkpoint keeps the pitch scale.
// Runs on the device CYXWIZ_TEST_ARRAYFIRE_BACKEND asks for.

#include "audio_file_test_util.h"
#include "held_out_mels.h"
#include "oracle/train_oracle_support.h"
#include "oracle/training_oracle_test.h"
#include "paired_speech_graph_test_util.h"
#include "recordings_run_test_util.h"

#include "../src/core/audio_manifest.h"
#include "../src/core/data_registry.h"
#include "../src/core/fitted_step.h"
#include "../src/core/graph_document.h"
#include "../src/core/media_training_recipe.h"
#include "../src/core/model_builder.h"
#include "../src/core/project_cache_dir.h"
#include "../src/core/recordings_batcher.h"
#include "../src/core/test_executor.h"
#include "../src/core/training_checkpoint.h"
#include "../src/core/training_executor.h"
#include "../src/gui/loaders/data_loader.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef CYXWIZ_SOURCE_ROOT
#error "CYXWIZ_SOURCE_ROOT must name the repository root"
#endif

namespace fs = std::filesystem;
namespace paired = cyxwiz::test::paired_graph;
namespace held_out = cyxwiz::test::held_out;
using Entry = cyxwiz::DataRegistry::AudioDatasetEntry;
using T = gui::NodeType;

namespace {

int failures = 0;

void Check(bool condition, const std::string& message) {
    std::printf("  %s %s\n", condition ? "ok  " : "FAIL", message.c_str());
    std::fflush(stdout);
    if (!condition) ++failures;
}

std::string Text(const char* format, double a, double b) {
    char text[96];
    std::snprintf(text, sizeof(text), format, a, b);
    return text;
}

// --- The tiny corpus ------------------------------------------------------

const std::map<char, double> kVowels = {{'a', 400}, {'e', 480}, {'i', 576}, {'o', 691}, {'u', 829}};
const std::map<std::string, double> kSpeakers = {{"low", 0.8}, {"mid", 1.0}, {"high", 1.25}};

void TestKnownPitches() {
    std::cout << "the tiny corpus: each character's pitch\n";
    cyxwiz::GraphDocument document;
    std::string error;
    if (!cyxwiz::ParseGraphDocument(
            cyxwiz::test::ReadText(fs::path(CYXWIZ_SOURCE_ROOT) / "examples/cyxgraph/speech/tiny_tts.cyxgraph"), document,
            error))
        throw std::runtime_error("the example graph does not load: " + error);
    paired::Graph g;
    g.nodes = document.nodes;
    g.links = document.links;
    g.next_node = document.next_node_id;
    g.next_pin = document.next_pin_id;
    g.next_link = document.next_link_id;
    Entry entry;
    for (auto& node : g.nodes) {
        if (node.type == T::DataLoader) g.loader = node.id;
        if (node.type != T::DataInput) continue;
        entry.paired = true;
        entry.labeled_subdirs = false;
        entry.csv_path = fs::path(CYXWIZ_SOURCE_ROOT) / node.parameters.at("file_path");
        entry.folder_path = entry.csv_path.parent_path();
        entry.target_sr = std::stoi(node.parameters.at("sample_rate"));
        entry.clip_mode = cyxwiz::AudioClipMode::Whole;
        entry.durations_mode = cyxwiz::AudioDurationsMode::Column;
        node.parameters["data_loaded"] = "true";
        node.parameters["configured"] = "true";
        node.parameters["dataset_name"] = "tiny_speech_pitch";
    }
    cyxwiz::LoadAudioManifest(entry);
    cyxwiz::DataRegistry::Instance().RegisterAudioDataset("tiny_speech_pitch", entry);
    const auto pitch =
        paired::AddPitch(g, paired::NodeNamed(g, "Length Regulator"), 32, {{"fmin", "250"}, {"fmax", "2000"}});
    const auto config = paired::Compile(g);
    Check(!config.HasErrors() && config.losses.size() == 3,
          "the example's graph with pitch compiles: " + paired::ErrorsOf(config));
    if (config.HasErrors()) return;

    auto built = cyxwiz::BuildExecutableFromConfig(config);
    if (!built.ok()) throw std::runtime_error("it does not build: " + built.error_message);
    built.model->SetTraining(false);
    const auto batcher =
        cyxwiz::MakeRecordingsBatcher(entry, config, config.batch_size, cyxwiz::AudioTrainingSplit(config));
    const auto learned = cyxwiz::test::LearnedBy(batcher->PrepareFittedSteps({}, true));
    batcher->PrepareData();
    const cyxwiz::PitchStatistics& scale = learned.pitch.value();
    const auto& names = learned.scaled_speakers;

    struct Seen {
        size_t right = 0, count = 0;
        double sum = 0.0;
    };
    std::map<std::pair<char, std::string>, Seen> vowels;
    std::map<char, Seen> silent;  // right: exactly 0
    size_t rows = 0;
    bool shapes = true;
    for (const auto phase : {cyxwiz::BatcherPhase::Train, cyxwiz::BatcherPhase::Val, cyxwiz::BatcherPhase::Test}) {
        batcher->SetPhase(phase);
        batcher->Reset();
        cyxwiz::TrainingPassBatches batches(*batcher, config);
        for (cyxwiz::TrainingStepInput step; batches.Next(step);) {
            (void)cyxwiz::ForwardStep(*built.model, config, step);
            const cyxwiz::Tensor average = built.model->OutputOf(pitch.average, g.Node(pitch.average).outputs.at(0).id);
            shapes = shapes && average.Shape().size() == 3 && average.Shape()[0] == step.size && average.Shape()[2] == 1;
            if (!shapes) break;
            const float* values = average.ReadData<float>();
            for (size_t b = 0; b < step.size; ++b, ++rows) {
                const auto& row = entry.manifest->rows.at(static_cast<size_t>(step.batch->row_ids.at(b)));
                const auto speaker = std::find(names.begin(), names.end(), row.speaker) - names.begin();
                const auto& part = scale.Of(static_cast<int32_t>(speaker));
                for (size_t t = 0; t < row.text.size(); ++t) {
                    const char c = row.text[t];
                    const float z = values[b * average.Shape()[1] + t];
                    if (const auto vowel = kVowels.find(c); vowel != kVowels.end()) {
                        Seen& seen = vowels[{c, row.speaker}];
                        const double hz = std::exp(part.mean + part.std * z);
                        seen.right += std::fabs(hz / (vowel->second * kSpeakers.at(row.speaker)) - 1.0) < 0.01;
                        seen.sum += z;
                        ++seen.count;
                    } else if (c == ' ' || c == 's') {
                        silent[c].right += z == 0.0f;
                        ++silent[c].count;
                    }
                }
            }
        }
    }
    Check(shapes && rows == 360 && vowels.size() == 15, "one value per character of the 360 recordings");
    std::string wrong;
    for (const auto& [key, seen] : vowels)
        if (seen.right * 100 < seen.count * 95)
            wrong += " '" + std::string(1, key.first) + "' of " + key.second + ": " + std::to_string(seen.right) + " of " +
                     std::to_string(seen.count) + ";";
    Check(wrong.empty(), "95 in 100 of each vowel, for each speaker, within 1% of the pitch it was made with" + wrong);
    Check(silent[' '].right == silent[' '].count && silent['s'].right * 100 >= silent['s'].count * 95,
          "a space has no pitch (" + std::to_string(silent[' '].right) + " of " + std::to_string(silent[' '].count) +
              "), and 95 in 100 of `s` have none (" + std::to_string(silent['s'].right) + " of " +
              std::to_string(silent['s'].count) + ")");
    double apart = 0.0;
    for (const auto& [c, hz] : kVowels) {
        const Seen &low = vowels[{c, "low"}], &mid = vowels[{c, "mid"}];
        apart += std::fabs(low.sum / static_cast<double>(low.count) - mid.sum / static_cast<double>(mid.count)) / 5.0;
    }
    // One scale for both would leave ln(1.25) over its std, more than 0.5.
    Check(apart < 0.25,
          "the same vowel of the low and the middle speaker reads nearly the same (" + std::to_string(apart) + " apart)");
    cyxwiz::DataRegistry::Instance().UnregisterAudioDataset("tiny_speech_pitch");
}

// --- A corpus whose melody the text does not tell ---------------------------

constexpr int kRate = 8000, kHop = 128;
constexpr size_t kRows = 96, kBins = 40;

// splitmix64: the same numbers on every compiler.
struct Draws {
    uint64_t state = 0;
    double Uniform() {
        uint64_t z = (state += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return static_cast<double>((z ^ (z >> 31)) >> 11) * (1.0 / 9007199254740992.0);
    }
    int Below(int count) { return static_cast<int>(Uniform() * count); }
};

struct Sound {
    std::vector<double> partials;  // the harmonics' sizes; empty: a hiss, or silence for a space
    int frames = 0;
};

const std::map<char, Sound> kSounds = {{'a', Sound{{1.0, 0.6, 0.3, 0.1, 0.05, 0.05}, 6}},
                                       {'e', Sound{{0.3, 1.0, 0.2, 0.5, 0.1, 0.1}, 5}},
                                       {'i', Sound{{0.8, 0.1, 0.1, 0.6, 0.6, 0.3}, 5}},
                                       {'o', Sound{{0.5, 0.9, 0.8, 0.1, 0.02, 0.02}, 7}},
                                       {'u', Sound{{1.0, 0.2, 0.05, 0.02, 0.02, 0.02}, 6}},
                                       {'s', Sound{{}, 4}},
                                       {' ', Sound{{}, 3}}};

// Two or three words of a vowel or two, an `s` after some; each word at 220 Hz
// moved by up to 5 semitones. Frame k is centred on sample k * kHop, so a
// character starts half a hop before its first frame's centre.
Entry WriteMelodies(const fs::path& folder) {
    fs::create_directories(folder / "wavs");
    std::ofstream out(folder / "metadata.csv", std::ios::binary);
    out << "file|text|durations\n";
    Draws draws{25122};
    for (size_t r = 0; r < kRows; ++r) {
        std::string text, durations;
        std::vector<float> samples;
        int at = 0;
        const int words = 2 + draws.Below(2);
        for (int w = 0; w < words; ++w) {
            std::string word = w ? " " : "";
            for (int v = 0, vowels = 1 + draws.Below(2); v < vowels; ++v) {
                word += "aeiou"[draws.Below(5)];
                if (draws.Uniform() < 0.3) word += 's';
            }
            const double hz = 220.0 * std::pow(2.0, (10.0 * draws.Uniform() - 5.0) / 12.0);
            for (const char c : word) {
                const Sound& sound = kSounds.at(c);
                const int first = std::max(0, at * kHop - kHop / 2), stop = (at + sound.frames) * kHop - kHop / 2;
                double total = 0.0;
                for (const double size : sound.partials) total += size;
                for (int s = first; s < stop; ++s) {
                    const double edge = std::min({s - first + 1, stop - s, 40}) / 40.0;
                    double value = 0.0;
                    if (c == 's') value = 0.1 * (2.0 * draws.Uniform() - 1.0);
                    for (size_t k = 0; k < sound.partials.size(); ++k)
                        value += 0.25 * sound.partials[k] / total *
                                 std::sin(6.283185307179586 * static_cast<double>(k + 1) * hz * (s - first) / kRate);
                    samples.push_back(static_cast<float>(edge * value));
                }
                at += sound.frames;
                durations += (durations.empty() ? "" : " ") + std::to_string(sound.frames);
            }
            text += word;
        }
        const std::string name = "wavs/m" + std::to_string(r) + ".wav";
        cyxwiz::test::WriteAudio(folder / name, cyxwiz::test::kWav, kRate, samples);
        out << name << '|' << text << '|' << durations << "\n";
    }
    out.close();
    Entry entry;
    entry.paired = true;
    entry.labeled_subdirs = false;
    entry.csv_path = folder / "metadata.csv";
    entry.folder_path = folder;
    entry.target_sr = kRate;
    entry.clip_mode = cyxwiz::AudioClipMode::Whole;
    entry.durations_mode = cyxwiz::AudioDurationsMode::Column;
    cyxwiz::LoadAudioManifest(entry);
    return entry;
}

// Text -> Embedding -> a Conv1D block -> Length Regulator -> a Conv1D block ->
// the Mel, L1 on the normalized log Mel; `pitch` adds the recordings' pitch
// (no head: nothing here speaks). 72 Train rows, 12 Validation, 12 Test.
paired::Graph MelodyGraph(bool pitch, int epochs) {
    auto frames = paired::SpeechFramesGraph(32, kBins, false);
    paired::Graph& g = frames.g;
    for (const auto& [key, value] : paired::Params{{"n_fft", "512"}, {"power", "1"}, {"scale", "log"}, {"floor", "1e-5"}})
        g.Node(frames.mel).parameters[key] = value;
    paired::InsertAfter(g, frames.mel, g.Add(T::Normalize, "Normalize", {{"statistics", "per_bin"}}));
    paired::AddConvBlock(g, frames.embedding, "Text", 3, 32);
    paired::AddConvBlock(g, frames.regulator, "Frame", 5, 32);
    if (pitch) paired::AddPitch(g, frames.regulator, 32, {{"fmin", "120"}, {"fmax", "400"}}, false);
    g.Node(g.speech).parameters["dataset_name"] = "melodies";
    for (const auto& [key, value] : paired::Params{{"train_ratio", "0.75"}, {"val_ratio", "0.125"}, {"test_ratio", "0.125"}})
        g.Node(g.split).parameters[key] = value;
    for (const auto& [key, value] :
         paired::Params{{"batch_size", "8"}, {"epochs", std::to_string(epochs)}, {"shuffle", "true"}})
        g.Node(g.loader).parameters[key] = value;
    g.Node(frames.adam).parameters["learning_rate"] = "0.003";
    g.Node(frames.adam).parameters["grad_clip_norm"] = "1.0";
    return g;
}

struct Run {
    std::shared_ptr<cyxwiz::IExecutableModel> model;
    cyxwiz::TrainingConfiguration trained;
    std::shared_ptr<const cyxwiz::LabelPolicy> labels;
    cyxwiz::TrainingMetrics metrics;
    std::map<std::string, std::vector<float>> parameters;
};

// A run from the start, with `keep` a checkpoint in `folder` every 4 steps, or
// one resumed from `resume_from`.
Run Train(const Entry& entry, cyxwiz::TrainingConfiguration config, const fs::path& folder, const fs::path& resume_from = {},
          bool keep = false) {
    if (config.HasErrors()) throw std::runtime_error("the graph does not compile: " + paired::ErrorsOf(config));
    config.model_seed = config.dataloader_seed = 7;
    config.num_workers = 0;
    config.early_stopping_patience = 0;
    config.save_best_checkpoint = false;
    config.checkpoint_dir = (folder / "checkpoints").string();
    cyxwiz::test::PinTrainingDevice();
    const auto recipe = cyxwiz::AudioTrainingRecipe(entry);
    if (!recipe) throw std::runtime_error(recipe.error);
    std::string error;
    auto executor = recipe.make(config, config.batch_size, error);
    if (!executor) throw std::runtime_error(error);
    if (!resume_from.empty()) {
        executor->SetResumeFrom(resume_from);
    } else if (keep) {
        executor->SetRunFolder(folder);
        executor->EnableResumeCheckpoints({"speech-pitch"}, 1000, 4);
    }
    executor->Train(config.epochs, config.batch_size);
    Run run;
    run.metrics = executor->GetMetrics();
    if (run.metrics.terminal_status != "completed")
        throw std::runtime_error("the run ended " + run.metrics.terminal_status + ": " + run.metrics.terminal_reason);
    run.trained = executor->GetConfig();
    run.labels = executor->GetLabelPolicy();
    for (const auto& [name, tensor] : executor->GetExecutableModel()->GetParameters()) {
        const float* data = tensor.ReadData<float>();
        run.parameters[name].assign(data, data + tensor.NumElements());
    }
    run.model = std::shared_ptr<cyxwiz::IExecutableModel>(executor->ReleaseModel());
    return run;
}

struct HeldOut {
    double error = 0.0;
    held_out::Detail detail;  // of the lower half of the bins
};

HeldOut Measure(const Entry& entry, const Run& run) {
    const auto batcher = cyxwiz::MakeRecordingsBatcher(entry, run.trained, run.trained.batch_size,
                                                           cyxwiz::AudioTrainingSplit(run.trained));
    (void)batcher->PrepareFittedSteps(run.trained.fitted_steps, false);
    auto mels = held_out::MelsOf(*run.model, run.trained, *batcher, cyxwiz::BatcherPhase::Test, 0);
    if (mels.size() != 12) throw std::runtime_error(std::to_string(mels.size()) + " held-out recordings, not 12");
    HeldOut out;
    out.error = held_out::MeanError(mels);
    held_out::UndoNormalize(mels, batcher->GetRoleTransform(), run.trained.fitted_steps);
    out.detail = held_out::DetailOf(mels, 0, kBins / 2);
    return out;
}

void TestPitchHelps(const Entry& entry, const fs::path& work) {
    std::cout << "a melody the text does not tell, without pitch and with it\n";
    const HeldOut plain = Measure(entry, Train(entry, paired::Compile(MelodyGraph(false, 30)), work / "plain"));
    const HeldOut pitched = Measure(entry, Train(entry, paired::Compile(MelodyGraph(true, 30)), work / "pitched"));
    std::printf("    held-out Mel loss %.4f and %.4f; low bins' detail %.3f and %.3f, the recordings' %.3f\n", plain.error,
                pitched.error, plain.detail.made, pitched.detail.made, plain.detail.recorded);
    Check(plain.error > 0.0 && pitched.error < 0.75 * plain.error,
          "with pitch the held-out Mel loss falls" +
              Text(" (%.3f of the other's, under %.2f)", pitched.error / plain.error, 0.75));
    Check(pitched.detail.made > 1.25 * plain.detail.made,
          "and its detail rises" +
              Text(" (%.2f times the other's, over %.2f)", pitched.detail.made / plain.detail.made, 1.25));
}

void TestResume(const Entry& entry, const fs::path& work) {
    std::cout << "stopped inside epoch 3 and resumed\n";
    const auto config = paired::Compile(MelodyGraph(true, 4));
    const Run straight = Train(entry, config, work / "straight", {}, true);
    std::string inside;
    for (const auto& item : fs::directory_iterator(work / "straight")) {
        const std::string name = item.path().filename().string();
        if (name.rfind("resume-0003-", 0) == 0 && name != cyxwiz::TrainingResumeCheckpointName(3, 0) &&
            (inside.empty() || name < inside))
            inside = name;
    }
    Check(!inside.empty(), "the straight run kept a checkpoint inside epoch 3");
    if (inside.empty()) return;
    std::string error;
    const auto checkpoint = cyxwiz::OpenCheckpoint(work / "straight" / inside, error);
    if (!checkpoint) throw std::runtime_error("it does not open: " + error);
    const auto* kept = cyxwiz::FindFittedStep(checkpoint->Preparation().fitted_steps, cyxwiz::kAudioPitchStatistics);
    const auto* used = cyxwiz::FindFittedStep(straight.trained.fitted_steps, cyxwiz::kAudioPitchStatistics);
    Check(kept && used && kept->fitted_on == 72 && kept->state == used->state,
          "the checkpoint keeps the pitch scale of the 72 Train recordings");
    fs::create_directories(work / "resumed");
    fs::copy(work / "straight" / inside, work / "resumed" / inside, fs::copy_options::recursive);
    const Run resumed = Train(entry, config, work / "resumed", work / "resumed" / inside);
    const bool exact = cyxwiz::test::TrainingTestDevice().name == "cpu";
    size_t compared = 0, differ = resumed.parameters.size() == straight.parameters.size() ? 0 : 1;
    for (const auto& [name, values] : straight.parameters) {
        const auto it = resumed.parameters.find(name);
        if (it == resumed.parameters.end() || it->second.size() != values.size()) {
            ++differ;
            continue;
        }
        for (size_t i = 0; i < values.size(); ++i, ++compared)
            differ += !(exact ? it->second[i] == values[i]
                              : std::fabs(it->second[i] - values[i]) <= 1e-6 + 1e-5 * std::fabs(values[i]));
    }
    Check(resumed.metrics.resume_exact && compared > 0 && differ == 0,
          "resumed from " + inside + ", it ends with the straight run's parameters (" + std::to_string(differ) + " of " +
              std::to_string(compared) + " differ) " + resumed.metrics.resume_not_exact_reason);

    // Run Test: the 12 test recordings by the run's own scale.
    const auto recipe = cyxwiz::AudioTrainingRecipe(entry);
    cyxwiz::TestExecutor tester(config, recipe.make_test);
    tester.SetModel(straight.model);
    tester.SetTrainedRun({straight.trained, straight.labels});
    tester.Test(config.batch_size);
    const auto tested = tester.GetMetrics();
    Check(tested.is_complete && tested.total_samples == 12 && std::isfinite(tested.test_loss) && tested.test_loss > 0.0f,
          "Run Test reads the 12 test recordings with their pitch (loss " + std::to_string(tested.test_loss) + ")");
}

}  // namespace

int main() {
    if (!cyxwiz::test::BeginTrainingOracleTest("test_speech_pitch_training")) return 1;
    const auto start = std::chrono::steady_clock::now();
    const fs::path work =
        fs::temp_directory_path() / ("cyxwiz_speech_pitch_" + std::to_string(start.time_since_epoch().count()));
    fs::create_directories(work);
    cyxwiz::SetProjectCacheRoot(work / "project");
    (void)cyxwiz::loaders::All();  // the loaders install the compiler's dataset hooks
    try {
        TestKnownPitches();
        const Entry entry = WriteMelodies(work / "melodies");
        cyxwiz::DataRegistry::Instance().RegisterAudioDataset("melodies", entry);
        TestResume(entry, work);
        TestPitchHelps(entry, work);
        cyxwiz::DataRegistry::Instance().UnregisterAudioDataset("melodies");
        const std::string device = cyxwiz::test::TrainingDeviceProblem();
        Check(device.empty(), "every run stayed on the test device " + device);
    } catch (const std::exception& e) {
        Check(false, std::string("threw: ") + e.what());
    }
    cyxwiz::SetProjectCacheRoot({});
    std::error_code ignored;
    fs::remove_all(work, ignored);
    const auto took = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start);
    std::printf("test_speech_pitch_training: %lld ms\n", static_cast<long long>(took.count()));
    std::cout << (failures ? "FAILED: " + std::to_string(failures) + " checks\n" : std::string("all checks passed\n"));
    return failures ? 1 : 0;
}
