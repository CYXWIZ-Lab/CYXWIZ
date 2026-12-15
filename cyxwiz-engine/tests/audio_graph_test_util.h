#pragma once

// Audio graphs for tests that run them from the Data Input to a trained model:
// three tones a small model tells apart, the graph around a feature node, its
// compile, and a run of the Engine's audio recipe on the test's device.

#include "audio_file_test_util.h"
#include "oracle/training_oracle_test.h"

#include "../src/core/audio_manifest.h"
#include "../src/core/data_registry.h"
#include "../src/core/graph_compiler.h"
#include "../src/core/graph_node_factory.h"
#include "../src/core/media_training_recipe.h"
#include "../src/core/training_executor.h"
#include "../src/core/training_recipe.h"
#include "../src/core/training_trace_collector.h"

#include <algorithm>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace cyxwiz::test::audio_graph {

namespace fs = std::filesystem;
using T = ::gui::NodeType;
using Params = std::map<std::string, std::string>;
using Entry = cyxwiz::DataRegistry::AudioDatasetEntry;

// 2000 samples of 8 kHz, n_fft 256, hop 128: 16 frames of 12 mel bands.
constexpr int kRate = 8000;
constexpr float kSeconds = 0.25f;
constexpr size_t kFrames = 16, kMels = 12, kClasses = 3, kClips = 24;

inline Entry WriteClips(const fs::path& folder) {
    const double hz[kClasses] = {300.0, 900.0, 2100.0};
    for (size_t i = 0; i < kClips; ++i)
        cyxwiz::test::WriteAudio(folder / std::string(1, static_cast<char>('a' + i % kClasses)) / ("c" + std::to_string(i) + ".wav"),
                                 cyxwiz::test::kWav, kRate,
                                 cyxwiz::test::Tone(1500 + 30 * i, hz[i % kClasses] * (1.0 + 0.004 * static_cast<double>(i)), kRate));
    Entry entry;
    entry.folder_path = folder;
    entry.target_sr = kRate;
    entry.max_duration = kSeconds;
    cyxwiz::LoadAudioManifest(entry);
    return entry;
}

struct Graph {
    std::vector<::gui::MLNode> nodes;
    std::vector<::gui::NodeLink> links;
    int next_node = 1, next_pin = 1;

    int Add(T type, const std::string& name, const Params& params = {}) {
        ::gui::MLNode node = ::gui::CreateGraphNode(type, name, next_node, next_pin);
        for (const auto& [key, value] : params) node.parameters[key] = value;
        nodes.push_back(std::move(node));
        return nodes.back().id;
    }
    ::gui::MLNode& Node(int id) {
        return *std::find_if(nodes.begin(), nodes.end(), [id](const ::gui::MLNode& n) { return n.id == id; });
    }
    void Link(int from, int to, size_t from_pin = 0, size_t to_pin = 0) {
        const int from_id = Node(from).outputs.at(from_pin).id, to_id = Node(to).inputs.at(to_pin).id;
        links.push_back({static_cast<int>(links.size()) + 1, from, from_id, to, to_id});
    }
};

using Layers = std::vector<std::pair<T, Params>>;

// Data Input -> Data Split -> Data Loader -> the feature node -> Normalize
// (its `statistics`; none when empty) -> `layers` -> Cross Entropy -> Adam.
// The last layer is the class scores.
inline Graph AudioGraph(const std::string& dataset, const Layers& layers, const Params& feature = {},
                        T feature_type = T::MelSpectrogram, const std::string& statistics = "per_clip") {
    Graph g;
    const int data = g.Add(T::DataInput, "Data Input", {{"file_category", "audio"}, {"dataset_name", dataset},
                                                        {"data_loaded", "true"}, {"configured", "true"}});
    const int split = g.Add(T::DataSplit, "Split", {{"train_ratio", "0.5"}, {"val_ratio", "0.25"}, {"test_ratio", "0.25"}});
    const int loader = g.Add(T::DataLoader, "Loader", {{"batch_size", "4"}, {"epochs", "6"}});
    Params params = {{"n_fft", "256"}, {"hop_length", "128"}, {"n_mels", std::to_string(kMels)}};
    for (const auto& [key, value] : feature) params[key] = value;
    const int features = g.Add(feature_type, "Features", params);
    g.Link(data, split);
    g.Link(split, loader);
    g.Link(loader, features);
    int last = features, n = 0;
    if (!statistics.empty()) {
        last = g.Add(T::Normalize, "Scaling", {{"statistics", statistics}});
        g.Link(features, last);
    }
    for (const auto& [type, layer_params] : layers) {
        const int layer = g.Add(type, "Layer " + std::to_string(++n), layer_params);
        g.Link(last, layer);
        last = layer;
    }
    const int loss = g.Add(T::CrossEntropyLoss, "Loss");
    g.Link(last, loss);
    g.Link(loader, loss, 1, 1);
    const int adam = g.Add(T::Adam, "Adam", {{"learning_rate", "0.02"}});
    g.Link(loss, adam);
    return g;
}

// The raw waveform (TOFIX251 251.10d): Data Input -> Data Split -> Data
// Loader -> `before` (nodes between the loader and the model, an Audio
// Augmentation or a Normalize) -> `layers` -> Cross Entropy -> Adam; no
// feature node.
inline Graph WaveformGraph(const std::string& dataset, const Layers& layers, const Layers& before = {}) {
    Graph g;
    const int data = g.Add(T::DataInput, "Data Input", {{"file_category", "audio"}, {"dataset_name", dataset},
                                                        {"data_loaded", "true"}, {"configured", "true"}});
    const int split = g.Add(T::DataSplit, "Split", {{"train_ratio", "0.5"}, {"val_ratio", "0.25"}, {"test_ratio", "0.25"}});
    const int loader = g.Add(T::DataLoader, "Loader", {{"batch_size", "4"}, {"epochs", "6"}});
    g.Link(data, split);
    g.Link(split, loader);
    int last = loader, n = 0;
    for (const auto& [type, params] : before) {
        const int node = g.Add(type, "Step " + std::to_string(++n), params);
        g.Link(last, node);
        last = node;
    }
    n = 0;
    for (const auto& [type, layer_params] : layers) {
        const int layer = g.Add(type, "Layer " + std::to_string(++n), layer_params);
        g.Link(last, layer);
        last = layer;
    }
    const int loss = g.Add(T::CrossEntropyLoss, "Loss");
    g.Link(last, loss);
    g.Link(loader, loss, 1, 1);
    const int adam = g.Add(T::Adam, "Adam", {{"learning_rate", "0.02"}});
    g.Link(loss, adam);
    return g;
}

inline cyxwiz::TrainingConfiguration Compile(const Graph& g) { return cyxwiz::GraphCompiler{}.Compile(g.nodes, g.links, false); }

inline std::string ErrorsOf(const cyxwiz::TrainingConfiguration& config) {
    std::string text;
    for (const auto& issue : config.issues)
        if (issue.level == cyxwiz::IssueLevel::Error) text += "[" + issue.node_name + "] " + issue.message + "; ";
    return text;
}

inline bool Has(const std::string& text, const std::string& part) { return text.find(part) != std::string::npos; }

struct Trained {
    cyxwiz::TrainingMetrics metrics;
    std::string error;
    cyxwiz::TrainingTraceSummary trace;
    std::shared_ptr<cyxwiz::IExecutableModel> model;
    std::optional<cyxwiz::TrainedRun> run;
};

// `prepare` sees the run before it starts (its checkpoints, a resume).
inline Trained Train(const Entry& entry, cyxwiz::TrainingConfiguration config, const fs::path& work,
                     const std::function<void(cyxwiz::TrainingExecutor&)>& prepare = {}) {
    Trained out;
    config.model_seed = 7;
    config.dataloader_seed = 7;
    config.checkpoint_dir = (work / "checkpoints").string();
    config.early_stopping_patience = 0;
    cyxwiz::test::PinTrainingDevice();
    auto executor = cyxwiz::AudioTrainingRecipe(entry).make(config, config.batch_size, out.error);
    if (!executor) return out;
    if (prepare) prepare(*executor);
    executor->Train(config.epochs, config.batch_size);
    out.metrics = executor->GetMetrics();
    out.trace = cyxwiz::TrainingTraceCollector::Instance().Snapshot();
    out.run = cyxwiz::TrainedRun{executor->GetConfig(), executor->GetLabelPolicy()};
    out.model = std::shared_ptr<cyxwiz::IExecutableModel>(executor->ReleaseModel());
    return out;
}

inline const Params kScores = {{"units", std::to_string(kClasses)}};

}  // namespace cyxwiz::test::audio_graph
