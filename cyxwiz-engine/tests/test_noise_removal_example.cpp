// The noise removal example does what its README says, on the device
// CYXWIZ_TEST_ARRAYFIRE_BACKEND asks for (TOFIX251 251.21d):
// examples/cyxgraph/noise_removal/noise_removal.cyxgraph on the voices of
// examples/datasets/spoken_digits and the noises of noises_and_rooms, then a
// voice and three noises it never heard, examples/datasets/noisy_digits.
//
//   - The committed graph compiles with nothing to report, and trains on two
//     voices: the third is Validation's, the fourth, the one in noisy_digits,
//     is Test's.
//   - Trained as committed: Run Test's SI-SDR gain on the fourth voice is above
//     its bound.
//   - What the window Clean a Recording does with the run's folder: each of the
//     three noisy files comes out closer to the clean one than its bound, and
//     is saved as a WAV file that holds that sound.
//
//   test_noise_removal_example                      the checks
//   test_noise_removal_example --seeds 1 2 3        trains with each seed and
//                                                   prints the figures the
//                                                   bounds and the README come from
//   test_noise_removal_example --save DIR           the checks, and the cleaned
//                                                   files kept in DIR to hear

#include "oracle/train_oracle_support.h"
#include "oracle/training_oracle_test.h"

#include "../src/core/async_task_manager.h"
#include "../src/core/audio_dataset_batcher.h"
#include "../src/core/audio_manifest.h"
#include "../src/core/clean_presentation.h"
#include "../src/core/clean_session.h"
#include "../src/core/data_registry.h"
#include "../src/core/graph_compiler.h"
#include "../src/core/graph_document.h"
#include "../src/core/media_training_recipe.h"
#include "../src/core/path_text.h"
#include "../src/core/project_cache_dir.h"
#include "../src/core/sound_gain.h"
#include "../src/core/test_executor.h"
#include "../src/core/training_executor.h"
#include "../src/gui/loaders/data_loader.h"

#include <cyxwiz/audio_processing.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#ifndef CYXWIZ_SOURCE_ROOT
#error "CYXWIZ_SOURCE_ROOT must name the repository root"
#endif

namespace fs = std::filesystem;
using Entry = cyxwiz::DataRegistry::AudioDatasetEntry;
using Job = cyxwiz::CleanSession::Job;

namespace {

int failures = 0;

void Check(bool condition, const std::string& message) {
    std::printf("  %s %s\n", condition ? "ok  " : "FAIL", message.c_str());
    std::fflush(stdout);
    if (!condition) ++failures;
}

const fs::path kRoot = CYXWIZ_SOURCE_ROOT;
const fs::path kGraph = kRoot / "examples" / "cyxgraph" / "noise_removal" / "noise_removal.cyxgraph";
const fs::path kNoisy = kRoot / "examples" / "datasets" / "noisy_digits";
const std::array<const char*, 3> kNoises = {"fan", "shower", "wind"};

// PROVISIONAL bounds, in dB: about half of what a smaller PyTorch model of this
// graph gave in one training (6.2; 2.6, 6.5, 3.2). No run of the Engine is
// behind them yet. Set them from this test's --seeds, with README.md's figures.
constexpr double kHeldOutBound = 3.0;
constexpr std::array<double, 3> kFileBounds = {1.0, 3.0, 1.5};  // kNoises

// --- The graph and its two sets --------------------------------------------

struct Example {
    cyxwiz::GraphDocument graph;
    std::string text;  // the file's
    Entry voices;
};

std::string Parameter(const gui::MLNode& node, const std::string& key) {
    const auto it = node.parameters.find(key);
    return it == node.parameters.end() ? std::string() : it->second;
}

// The committed graph, and the sets of its Data Inputs loaded and registered as
// the Studio's loader does.
Example Open() {
    Example example;
    example.text = cyxwiz::test::ReadText(kGraph);
    std::string error;
    if (!cyxwiz::ParseGraphDocument(example.text, example.graph, error))
        throw std::runtime_error("the example does not load: " + error);
    size_t inputs = 0;
    for (auto& node : example.graph.nodes) {
        if (node.type != gui::NodeType::DataInput) continue;
        ++inputs;
        const fs::path folder = Parameter(node, "folder_path"), csv = Parameter(node, "audio_labels_csv");
        Check(folder.is_relative() && fs::exists(kRoot / folder) && (csv.empty() || fs::exists(kRoot / csv)),
              "'" + node.name + "' names files of the repository");
        Entry entry;
        entry.folder_path = kRoot / folder;
        entry.labeled_subdirs = Parameter(node, "audio_layout") == "0";
        if (!csv.empty()) {
            entry.csv_path = kRoot / csv;
            entry.filename_col = Parameter(node, "audio_filename_col");
            entry.label_col = Parameter(node, "audio_label_col");
            entry.group_col = Parameter(node, "audio_group_col");
        }
        entry.target_sr = std::stoi(Parameter(node, "sample_rate"));
        entry.clip_mode = cyxwiz::AudioClipMode::Whole;
        cyxwiz::LoadAudioManifest(entry);
        cyxwiz::DataRegistry::Instance().RegisterAudioDataset(Parameter(node, "dataset_name"), entry);
        if (!csv.empty()) example.voices = entry;
        node.parameters["data_loaded"] = "true";
        node.parameters["configured"] = "true";
    }
    Check(inputs == 2 && example.voices.num_samples == 400, "400 clips of voices, and the noises");
    return example;
}

// The compiled graph; every issue but an Info is a failure.
cyxwiz::TrainingConfiguration CompileExample(const Example& example) {
    const auto config = cyxwiz::GraphCompiler{}.Compile(example.graph.nodes, example.graph.links, false);
    std::string issues;
    for (const auto& issue : config.issues)
        if (issue.level != cyxwiz::IssueLevel::Info) issues += "[" + issue.node_name + "] " + issue.message + "; ";
    Check(config.is_valid && issues.empty() && config.losses.size() == 2,
          "the graph compiles, two losses, nothing to report " + issues);
    return config;
}

// Whose voices each part of the run holds: 0_lucas_3.wav is lucas's.
void TestVoices(const Example& example, const cyxwiz::TrainingConfiguration& config) {
    std::puts("who is heard where");
    std::shared_ptr<const cyxwiz::LabelPolicy> labels;
    auto batcher = cyxwiz::MakeAudioTrainingBatcher(example.voices, config, config.batch_size,
                                                    cyxwiz::AudioTrainingSplit(config), &labels);
    (void)cyxwiz::ReadAugmentationRecordings(*batcher, config);
    batcher->PrepareFittedSteps({}, true);
    const auto heard = [&](cyxwiz::BatcherPhase phase, size_t& clips) {
        std::set<std::string> voices;
        batcher->SetPhase(phase);
        batcher->BeginEpoch(1);
        clips = 0;
        for (size_t left = batcher->GetNumBatches(); left > 0; --left) {
            const cyxwiz::Batch batch = batcher->GetNextBatch();
            for (const auto row : batch.row_ids) {
                const std::string name = fs::path(example.voices.manifest->rows.at(static_cast<size_t>(row)).path).stem().string();
                const size_t from = name.find('_') + 1;
                voices.insert(name.substr(from, name.rfind('_') - from));
                ++clips;
            }
        }
        return voices;
    };
    size_t train = 0, validation = 0, test = 0;
    const auto in_train = heard(cyxwiz::BatcherPhase::Train, train);
    const auto in_validation = heard(cyxwiz::BatcherPhase::Val, validation);
    const auto in_test = heard(cyxwiz::BatcherPhase::Test, test);
    Check(in_train == std::set<std::string>{"george", "jackson"} && train == 200,
          "training hears george and jackson, " + std::to_string(train) + " clips");
    Check(in_validation == std::set<std::string>{"theo"} && validation == 100,
          "Validation hears theo, " + std::to_string(validation) + " clips");
    Check(in_test == std::set<std::string>{"lucas"} && test == 100,
          "Test hears lucas, whose voice noisy_digits holds, " + std::to_string(test) + " clips");
}

// --- Trained and cleaning --------------------------------------------------

struct Cleaned {
    double before = 0.0, after = 0.0;  // SI-SDR against clean.wav, in dB
    bool saved = false;                // the WAV file holds the sound, at its rate and length
};

struct Trained {
    std::string problem;
    size_t epochs = 0, tested = 0;
    int best_epoch = 0;
    double validation = 0.0, held_out = 0.0;  // the gains: the best epoch's, and Run Test's
    double before = 0.0;                      // Run Test's noisy clips
    std::array<Cleaned, 3> files{};
    double seconds = 0.0;
};

cyxwiz::CleanSession::Status Over(const cyxwiz::CleanSession& session) {
    while (session.Now().job != Job::None) std::this_thread::sleep_for(std::chrono::milliseconds(2));
    return session.Now();
}

// The three files through the window's own path, from the run's folder.
std::string CleanFiles(const fs::path& run, const fs::path& saved, std::array<Cleaned, 3>& out) {
    using cyxwiz::AudioProcessing;
    cyxwiz::CleanSession session;
    std::string refused = session.Load(run);
    if (const auto now = Over(session); !now.facts) return refused + now.load_error;
    fs::create_directories(saved);
    for (size_t i = 0; i < kNoises.size(); ++i) {
        const fs::path noisy = kNoisy / (std::string(kNoises[i]) + ".wav");
        refused = session.Clean(noisy, {0.0f, kNoisy / "clean.wav"});
        const auto now = Over(session);
        if (!refused.empty() || !now.run_error.empty() || !now.result) return refused + now.run_error;
        const auto& with = now.result->comparison;
        if (!with || !with->before_db || !with->after_db) return "no comparison with clean.wav " + (with ? with->error : "");
        out[i].before = *with->before_db;
        out[i].after = *with->after_db;
        const auto& sound = *now.result->after;
        const fs::path file = saved / cyxwiz::clean::SuggestedName(noisy);
        const auto written = AudioProcessing::WriteAudioFile(file, sound, now.result->recording->sample_rate);
        const auto read = AudioProcessing::ReadAudio(file);
        double off = read.samples.size() == sound.size() ? 0.0 : 1.0;
        for (size_t s = 0; s < std::min(sound.size(), read.samples.size()); ++s)
            off = std::max(off, std::fabs(static_cast<double>(std::clamp(sound[s], -1.0f, 1.0f)) - read.samples[s]));
        out[i].saved = written.valid && read.sample_rate == 8000 && off <= 1.0 / 32768.0 &&
                       sound.size() == AudioProcessing::ReadAudio(noisy).samples.size();
    }
    return {};
}

// The committed graph trained as it is (with `seed`, when 0 or above, in place
// of its seeds), tested, and used from its run's folder.
Trained TrainAndClean(const Example& example, cyxwiz::TrainingConfiguration config, const fs::path& run, int seed,
                      const fs::path& saved) {
    Trained out;
    if (seed >= 0) config.model_seed = config.dataloader_seed = seed;
    config.checkpoint_dir = (run / "checkpoints").string();
    cyxwiz::test::PinTrainingDevice();
    const auto recipe = cyxwiz::AudioTrainingRecipe(example.voices);
    if (!recipe) return {recipe.error};
    const auto start = std::chrono::steady_clock::now();
    auto executor = recipe.make(config, config.batch_size, out.problem);
    if (!executor) return out;
    executor->SetRunFolder(run);
    cyxwiz::RunIdentity identity;
    identity.run_id = "noise_removal";
    identity.graph_json = example.text;
    executor->EnableResumeCheckpoints(identity);
    executor->Train(config.epochs, config.batch_size);
    out.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    const auto metrics = executor->GetMetrics();
    if ((metrics.terminal_status != "completed" && metrics.terminal_status != "early_stopped") || !metrics.best_val_measure)
        return {metrics.terminal_status + ": " + metrics.terminal_reason};
    out.epochs = metrics.val_measure_history.size();
    out.best_epoch = metrics.best_measure_epoch;
    out.validation = *metrics.best_val_measure;

    cyxwiz::TestExecutor tester(config, recipe.make_test);
    tester.SetTrainedRun(cyxwiz::TrainedRun{executor->GetConfig(), executor->GetLabelPolicy()});
    tester.SetModel(std::shared_ptr<cyxwiz::IExecutableModel>(executor->ReleaseModel()));
    tester.Test(config.batch_size);
    const auto tested = tester.GetMetrics();
    out.tested = static_cast<size_t>(tested.total_samples);
    const auto* before = tested.test_measure.Figure("before_db");
    if (!tested.measure || tested.measure->key != cyxwiz::kSiSdrGainKey || !tested.test_measure.value || !before)
        return {"Run Test gives no SI-SDR gain"};
    out.held_out = *tested.test_measure.value;
    out.before = before->value;
    out.problem = CleanFiles(run, saved, out.files);
    return out;
}

void Print(const Trained& t, int seed) {
    std::printf("    seed %d, %zu epochs, best %d: validation gain %.2f dB; Run Test on %zu clips %.2f dB (%.2f before)", seed,
                t.epochs, t.best_epoch, t.validation, t.tested, t.held_out, t.before);
    for (size_t i = 0; i < kNoises.size(); ++i)
        std::printf("; %s %.2f to %.2f dB (%+.2f)", kNoises[i], t.files[i].before, t.files[i].after,
                    t.files[i].after - t.files[i].before);
    std::printf("; %.0f s %s\n", t.seconds, t.problem.c_str());
    std::fflush(stdout);
}

void TestTrainedAndCleaning(const Example& example, const cyxwiz::TrainingConfiguration& config, const fs::path& run,
                            const fs::path& saved) {
    std::puts("trained as committed, then cleaning");
    const Trained t = TrainAndClean(example, config, run, -1, saved);
    Print(t, config.model_seed);
    Check(t.problem.empty() && t.tested == 100, "it trains, is tested on 100 clips and cleans " + t.problem);
    if (!t.problem.empty()) return;
    Check(t.held_out > kHeldOutBound, "a voice it never heard comes " + std::to_string(t.held_out) +
                                          " dB closer to clean, over " + std::to_string(kHeldOutBound));
    for (size_t i = 0; i < kNoises.size(); ++i) {
        const double gain = t.files[i].after - t.files[i].before;
        Check(std::fabs(t.files[i].before - 5.0) < 0.5,
              std::string(kNoises[i]) + ".wav: the voice stands 5 dB above the noise (" +
                  std::to_string(t.files[i].before) + ")");
        Check(gain > kFileBounds[i] && t.files[i].saved,
              "that voice under a noise it never heard: " + std::to_string(gain) + " dB closer, over " +
                  std::to_string(kFileBounds[i]) + ", and saved");
    }
}

}  // namespace

int main(int argc, char** argv) {
    const std::vector<std::string> arguments(argv + 1, argv + argc);
    if (!cyxwiz::test::BeginTrainingOracleTest("test_noise_removal_example")) return 1;
    const auto start = std::chrono::steady_clock::now();
    const fs::path work =
        fs::temp_directory_path() / ("cyxwiz_noise_example_" + std::to_string(start.time_since_epoch().count()));
    fs::create_directories(work);
    cyxwiz::SetProjectCacheRoot(work / "project");
    (void)cyxwiz::loaders::All();  // the loaders install the compiler's dataset hooks
    try {
        const Example example = Open();
        const auto config = CompileExample(example);
        if (!arguments.empty() && arguments[0] == "--seeds") {
            for (size_t i = 1; i < arguments.size(); ++i)
                Print(TrainAndClean(example, config, work / arguments[i], std::stoi(arguments[i]), work / arguments[i] / "saved"),
                      std::stoi(arguments[i]));
        } else {
            TestVoices(example, config);
            const bool keep = arguments.size() == 2 && arguments[0] == "--save";
            TestTrainedAndCleaning(example, config, work / "run",
                                   keep ? cyxwiz::PathFromText(arguments[1]) : work / "saved");
        }
        const std::string device = cyxwiz::test::TrainingDeviceProblem();
        Check(device.empty(), "every run stayed on the test device " + device);
    } catch (const std::exception& e) {
        Check(false, std::string("threw: ") + e.what());
    }
    cyxwiz::AsyncTaskManager::Instance().Shutdown();
    cyxwiz::SetProjectCacheRoot({});
    std::error_code ec;
    fs::remove_all(work, ec);
    std::printf("%s\n", failures ? ("FAILED: " + std::to_string(failures) + " checks").c_str() : "all checks passed");
    return failures ? 1 : 0;
}
