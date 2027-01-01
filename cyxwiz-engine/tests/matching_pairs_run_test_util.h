#pragma once

// A made-up paired speech set for the tests that train a graph of two encoders
// on matching pairs, and a run of it as the Engine trains it.
//
// 64 recordings: a tone of one of 8 pitches and one of 8 lengths, no two rows
// alike. The text says both: a letter for the pitch, then a mark for each step
// of the length ("c---"). Each block of 8 rows holds every pitch and every
// length once, so a batch of a block has 8 different items, and Train (the
// first half) hears every pitch and length but not every pairing of them.
//
// Learnable: each text is its recording's. Shuffled: the same texts given to
// recordings at random, so a text says nothing about its sound and a model can
// only learn the Train rows by heart.

#include "audio_file_test_util.h"
#include "oracle/training_oracle_test.h"
#include "paired_speech_graph_test_util.h"

#include "../src/core/audio_manifest.h"
#include "../src/core/data_registry.h"
#include "../src/core/media_training_recipe.h"
#include "../src/core/project_cache_dir.h"
#include "../src/core/recordings_batcher.h"
#include "../src/core/training_executor.h"
#include "../src/core/training_recipe.h"
#include "../src/core/training_trace_collector.h"
#include "../src/gui/loaders/data_loader.h"

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace cyxwiz::test::pair_runs {

namespace fs = std::filesystem;
namespace paired = cyxwiz::test::paired_graph;
using Entry = cyxwiz::DataRegistry::AudioDatasetEntry;
using Params = paired::Params;

constexpr int kRate = 8000;
constexpr size_t kPitches = 8, kLengths = 8, kRows = kPitches * kLengths;
constexpr size_t kTrainRows = 32, kHeldOutRows = 16;  // Validation and Test: 16 each

inline std::string TextOf(size_t row) {
    const size_t pitch = row % kPitches, length = (pitch + row / kPitches) % kLengths;
    return std::string(1, static_cast<char>('a' + pitch)) + std::string(length + 1, '-');
}

inline std::vector<float> SoundOf(size_t row) {
    const size_t pitch = row % kPitches, length = (pitch + row / kPitches) % kLengths;
    // 250 Hz to 3.1 kHz; 0.08 s to 0.36 s: 6 to 23 frames of the graph's Mel.
    return cyxwiz::test::Tone(640 + 320 * length, 250.0 * std::pow(2.0, 0.52 * static_cast<double>(pitch)), kRate, 0.3);
}

// The set in `folder`, its texts their recordings' or `shuffled`. With
// `repeated`, the last row says and sounds the same as the row 3 before it: two
// rows of the last batch of 6 that are one item.
inline Entry WritePairs(const fs::path& folder, bool shuffled = false, bool repeated = false) {
    std::vector<size_t> text_of(kRows);
    for (size_t r = 0; r < kRows; ++r) text_of[r] = r;
    std::mt19937 random(5);
    if (shuffled)
        for (size_t r = kRows - 1; r > 0; --r) std::swap(text_of[r], text_of[random() % (r + 1)]);
    fs::create_directories(folder / "wavs");
    std::ofstream out(folder / "metadata.csv", std::ios::binary);
    out << "file|text|speaker\n";
    for (size_t r = 0; r < kRows; ++r) {
        const size_t item = repeated && r == kRows - 1 ? r - 3 : r;
        const std::string name = "wavs/r" + std::to_string(r) + ".wav";
        cyxwiz::test::WriteAudio(folder / name, cyxwiz::test::kWav, kRate, SoundOf(item));
        out << name << '|' << TextOf(text_of[item]) << "|ann\n";
    }
    out.close();
    Entry entry;
    entry.paired = true;
    entry.labeled_subdirs = false;
    entry.csv_path = folder / "metadata.csv";
    entry.folder_path = folder;
    entry.target_sr = kRate;
    entry.clip_mode = cyxwiz::AudioClipMode::Whole;
    cyxwiz::LoadAudioManifest(entry);
    return entry;
}

// The set registered under a name for as long as this lives.
class Registered {
public:
    Registered(std::string name, const Entry& entry) : name_(std::move(name)) {
        cyxwiz::DataRegistry::Instance().RegisterAudioDataset(name_, entry);
    }
    ~Registered() { cyxwiz::DataRegistry::Instance().UnregisterAudioDataset(name_); }
    Registered(const Registered&) = delete;
    Registered& operator=(const Registered&) = delete;

private:
    std::string name_;
};

// The graph of paired_speech_graph_test_util.h on that set: `form` softmax or
// sigmoid, Adam at 0.02, shuffled batches. The scale and the bias start where a
// batch of 8 rows learns fast (the defaults are the papers', for thousands of
// rows a batch); a bias of -2 says "one of 8".
inline paired::MatchingPairs PairsGraph(const std::string& form, int epochs, int batch, const Params& layer = {}) {
    Params settings = {{"form", form}, {"start_scale", "5"}, {"start_bias", "-2"}};
    for (const auto& [key, value] : layer) settings[key] = value;
    paired::MatchingPairs m = paired::MatchingPairsGraph(
        settings, {{"batch_size", std::to_string(batch)}, {"epochs", std::to_string(epochs)}, {"shuffle", "true"}});
    m.g.Node(m.adam).parameters["learning_rate"] = "0.02";
    return m;
}

inline std::vector<float> Floats(const cyxwiz::Tensor& tensor) {
    const float* data = tensor.ReadData<float>();
    return std::vector<float>(data, data + tensor.NumElements());
}

using Weights = std::map<std::string, std::vector<float>>;

inline Weights WeightsOf(cyxwiz::IExecutableModel& model) {
    Weights out;
    for (const auto& [name, tensor] : model.GetParameters()) out[name] = Floats(tensor);
    return out;
}

// The one value of the parameter whose name ends with `name` ("log_scale").
inline float One(const Weights& weights, const std::string& name) {
    for (const auto& [key, values] : weights)
        if (key.size() > name.size() && key.compare(key.size() - name.size(), name.size(), name) == 0) return values.at(0);
    return std::nanf("");
}

struct Run {
    std::string error;
    cyxwiz::TrainingMetrics metrics;
    std::vector<float> batch_accuracies, epoch_accuracies;  // what the callbacks were given
    std::vector<float> epoch_val_losses;
    std::vector<float> epoch_seconds;
    cyxwiz::TrainingTraceSummary trace;
    std::string saved_under;  // the run its layer snapshots are saved under; empty without any
    std::shared_ptr<cyxwiz::IExecutableModel> model;
    std::optional<cyxwiz::TrainedRun> trained;
    Weights weights;

    bool Completed() const { return error.empty() && metrics.terminal_status == "completed"; }
    std::string Status() const { return metrics.terminal_status + ": " + metrics.terminal_reason + error; }
};

// The run through the recipe the Engine hands a paired set to, on the test's
// device, with the seeds and the log interval `config` holds. `prepare` sees the
// run before it starts (its checkpoints, a resume).
inline Run TrainAsConfigured(const Entry& entry, cyxwiz::TrainingConfiguration config, const fs::path& folder,
                             const std::function<void(cyxwiz::TrainingExecutor&)>& prepare = {}) {
    Run out;
    config.checkpoint_dir = (folder / "checkpoints").string();
    cyxwiz::test::PinTrainingDevice();
    auto executor = cyxwiz::AudioTrainingRecipe(entry).make(config, config.batch_size, out.error);
    if (!executor) return out;
    if (prepare) prepare(*executor);
    executor->Train(
        config.epochs, config.batch_size,
        [&](int, int, int, float, float accuracy) { out.batch_accuracies.push_back(accuracy); },
        [&](int, float, float train_accuracy, float val_loss, float val_accuracy, float seconds) {
            out.epoch_seconds.push_back(seconds);
            out.epoch_accuracies.push_back(train_accuracy);
            out.epoch_accuracies.push_back(val_accuracy);
            out.epoch_val_losses.push_back(val_loss);
        });
    out.metrics = executor->GetMetrics();
    out.trace = cyxwiz::TrainingTraceCollector::Instance().Snapshot();
    if (const auto snapshots = executor->LayerSnapshots(); !snapshots.empty()) out.saved_under = snapshots.back().run_id;
    out.trained = cyxwiz::TrainedRun{executor->GetConfig(), executor->GetLabelPolicy()};
    out.model = std::shared_ptr<cyxwiz::IExecutableModel>(executor->ReleaseModel());
    if (out.model) out.weights = WeightsOf(*out.model);
    return out;
}

// The same from fixed seeds, every batch logged.
inline Run TrainPairs(const Entry& entry, cyxwiz::TrainingConfiguration config, const fs::path& folder,
                      const std::function<void(cyxwiz::TrainingExecutor&)>& prepare = {}) {
    config.model_seed = 7;
    config.dataloader_seed = 7;
    config.log_interval = 1;
    return TrainAsConfigured(entry, std::move(config), folder, prepare);
}

// The batcher a run of `config` reads, its text steps fitted, or those `config`
// (a trained run's) holds.
inline std::shared_ptr<cyxwiz::RecordingsBatcher> PairsBatcher(const Entry& entry, const cyxwiz::TrainingConfiguration& config,
                                                              int batch) {
    auto batcher = cyxwiz::MakeRecordingsBatcher(entry, config, batch, cyxwiz::AudioTrainingSplit(config));
    batcher->PrepareFittedSteps(config.fitted_steps, config.fitted_steps.empty());
    batcher->PrepareData();
    return batcher;
}

}  // namespace cyxwiz::test::pair_runs
