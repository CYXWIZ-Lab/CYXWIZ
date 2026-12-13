// Audio graphs from the Data Input to a trained model: the features are
// computed on the run's device from one upload of the waveforms, the model
// reads them as [frames, bins] samples in every layout it has (Flatten, Conv1D,
// recurrent, Transformer, an image through a Reshape, branches), and what
// cannot work is refused before training: clips too short for the node's FFT
// size, a Dense or a Batch Norm straight on the features. Run Test, Local Debug
// and the synthetic sample read the same layout.
// Runs on the device CYXWIZ_TEST_ARRAYFIRE_BACKEND asks for, Strict.

#include "audio_file_test_util.h"
#include "oracle/training_oracle_test.h"
#include "role_transform_test_util.h"

#include "../src/core/audio_dataset_batcher.h"
#include "../src/core/audio_manifest.h"
#include "../src/core/debug_executor.h"
#include "../src/core/debug_sample_source.h"
#include "../src/core/execution_placement_plan.h"
#include "../src/core/graph_compiler.h"
#include "../src/core/graph_node_factory.h"
#include "../src/core/media_training_recipe.h"
#include "../src/core/spatial_head_module.h"
#include "../src/core/synthetic_batch.h"
#include "../src/core/test_executor.h"
#include "../src/core/training_executor.h"
#include "../src/core/training_recipe.h"
#include "../src/core/training_trace_collector.h"
#include "../src/gui/loaders/data_loader.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <functional>
#include <iostream>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace fs = std::filesystem;
using T = gui::NodeType;
using Params = std::map<std::string, std::string>;
using Entry = cyxwiz::DataRegistry::AudioDatasetEntry;

namespace {

int failures = 0;

void Check(bool condition, const std::string& message) {
    std::printf("  %s %s\n", condition ? "ok  " : "FAIL", message.c_str());
    std::fflush(stdout);
    if (!condition) ++failures;
}

// 2000 samples of 8 kHz, n_fft 256, hop 128: 16 frames of 12 mel bands.
constexpr int kRate = 8000;
constexpr float kSeconds = 0.25f;
constexpr size_t kFrames = 16, kMels = 12, kClasses = 3, kClips = 24;

Entry WriteClips(const fs::path& folder) {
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
    std::vector<gui::MLNode> nodes;
    std::vector<gui::NodeLink> links;
    int next_node = 1, next_pin = 1;

    int Add(T type, const std::string& name, const Params& params = {}) {
        gui::MLNode node = gui::CreateGraphNode(type, name, next_node, next_pin);
        for (const auto& [key, value] : params) node.parameters[key] = value;
        nodes.push_back(std::move(node));
        return nodes.back().id;
    }
    gui::MLNode& Node(int id) {
        return *std::find_if(nodes.begin(), nodes.end(), [id](const gui::MLNode& n) { return n.id == id; });
    }
    void Link(int from, int to, size_t from_pin = 0, size_t to_pin = 0) {
        const int from_id = Node(from).outputs.at(from_pin).id, to_id = Node(to).inputs.at(to_pin).id;
        links.push_back({static_cast<int>(links.size()) + 1, from, from_id, to, to_id});
    }
};

using Layers = std::vector<std::pair<T, Params>>;

// Data Input -> Data Split -> Data Loader -> the feature node -> `layers` ->
// Cross Entropy -> Adam. The last layer is the class scores.
Graph AudioGraph(const std::string& dataset, const Layers& layers, const Params& feature = {}, T feature_type = T::MelSpectrogram) {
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

cyxwiz::TrainingConfiguration Compile(const Graph& g) { return cyxwiz::GraphCompiler{}.Compile(g.nodes, g.links, false); }

std::string ErrorsOf(const cyxwiz::TrainingConfiguration& config) {
    std::string text;
    for (const auto& issue : config.issues)
        if (issue.level == cyxwiz::IssueLevel::Error) text += "[" + issue.node_name + "] " + issue.message + "; ";
    return text;
}

bool Has(const std::string& text, const std::string& part) { return text.find(part) != std::string::npos; }

struct Trained {
    cyxwiz::TrainingMetrics metrics;
    std::string error;
    cyxwiz::TrainingTraceSummary trace;
    std::shared_ptr<cyxwiz::IExecutableModel> model;
    std::optional<cyxwiz::TrainedRun> run;
};

Trained Train(const Entry& entry, cyxwiz::TrainingConfiguration config, const fs::path& work) {
    Trained out;
    config.model_seed = 7;
    config.dataloader_seed = 7;
    config.checkpoint_dir = (work / "checkpoints").string();
    config.early_stopping_patience = 0;
    cyxwiz::test::PinTrainingDevice();
    auto executor = cyxwiz::AudioTrainingRecipe(entry).make(config, config.batch_size, out.error);
    if (!executor) return out;
    executor->Train(config.epochs, config.batch_size);
    out.metrics = executor->GetMetrics();
    out.trace = cyxwiz::TrainingTraceCollector::Instance().Snapshot();
    out.run = cyxwiz::TrainedRun{executor->GetConfig(), executor->GetLabelPolicy()};
    out.model = std::shared_ptr<cyxwiz::IExecutableModel>(executor->ReleaseModel());
    return out;
}

const Params kScores = {{"units", std::to_string(kClasses)}};

void TestEveryLayoutTrains(const Entry& entry, const fs::path& work) {
    std::cout << "what reads the features\n";
    const std::string width = std::to_string(kMels);
    const std::vector<std::pair<std::string, Layers>> models = {
        {"Flatten -> Dense", {{T::Flatten, {}}, {T::Dense, kScores}}},
        {"ReLU -> Flatten -> Dense", {{T::ReLU, {}}, {T::Flatten, {}}, {T::Dense, kScores}}},
        {"Conv1D -> ReLU -> Flatten -> Dense",
         {{T::Conv1D, {{"filters", "8"}, {"kernel_size", "3"}}}, {T::ReLU, {}}, {T::Flatten, {}}, {T::Dense, kScores}}},
        {"Conv1D -> Global Avg Pool -> Dense",
         {{T::Conv1D, {{"filters", "8"}, {"kernel_size", "3"}}}, {T::ReLU, {}}, {T::GlobalAvgPool, {}}, {T::Dense, kScores}}},
        {"LSTM -> Dense", {{T::LSTM, {{"hidden_size", "8"}}}, {T::Dense, kScores}}},
        {"GRU (every step) -> Flatten -> Dense",
         {{T::GRU, {{"hidden_size", "8"}, {"return_sequences", "true"}}}, {T::Flatten, {}}, {T::Dense, kScores}}},
        {"Layer Norm -> LSTM -> Dense", {{T::LayerNorm, {}}, {T::LSTM, {{"hidden_size", "8"}}}, {T::Dense, kScores}}},
        {"Transformer Encoder -> Flatten -> Dense",
         {{T::TransformerEncoder, {{"d_model", width}, {"nhead", "2"}, {"num_heads", "2"}, {"dim_feedforward", "16"}, {"dropout", "0"}}},
          {T::Flatten, {}}, {T::Dense, kScores}}},
        {"Time Distributed -> Flatten -> Dense", {{T::TimeDistributed, {{"units", "6"}}}, {T::Flatten, {}}, {T::Dense, kScores}}},
        {"Reshape to an image -> Conv2D -> Flatten -> Dense",
         {{T::Reshape, {{"shape", std::to_string(kFrames) + "," + width + ",1"}}},
          {T::Conv2D, {{"filters", "4"}, {"kernel_size", "3"}}}, {T::ReLU, {}}, {T::Flatten, {}}, {T::Dense, kScores}}},
    };
    for (const auto& [name, layers] : models) {
        const auto config = Compile(AudioGraph("audio_training", layers));
        const bool image = layers.front().first == T::Reshape;
        const std::vector<size_t> sample = image ? std::vector<size_t>{kFrames, kMels, 1} : std::vector<size_t>{kFrames, kMels};
        if (!config.is_valid || config.input_shape != sample || config.input_size != kFrames * kMels) {
            Check(false, name + ": compiles for samples of 16 frames x 12 bands (" + ErrorsOf(config) + ")");
            continue;
        }
        const Trained trained = Train(entry, config, work);
        std::printf("    %-52s loss %.3f -> %.3f, train %.2f\n", name.c_str(),
                    trained.metrics.loss_history.empty() ? -1.0f : trained.metrics.loss_history.front(),
                    trained.metrics.train_loss, trained.metrics.train_accuracy);
        Check(trained.error.empty() && trained.metrics.terminal_status == "completed" &&
                  trained.metrics.train_accuracy > 0.9f,
              name + ": compiles for [16, 12] samples and learns the three tones (" + trained.error + " " +
                  trained.metrics.terminal_status + " " + trained.metrics.terminal_reason + ")");
    }

    // Two layers read the features at once.
    Graph g = AudioGraph("audio_training", {{T::Flatten, {}}, {T::Dense, {{"units", "8"}}}, {T::Add, {}}, {T::Dense, kScores}});
    int features = 0, add = 0;
    for (const auto& node : g.nodes) {
        if (node.type == T::MelSpectrogram) features = node.id;
        if (node.type == T::Add) add = node.id;
    }
    const int recurrent = g.Add(T::LSTM, "Branch", {{"hidden_size", "8"}});
    g.Link(features, recurrent);
    g.Link(recurrent, add, 0, 1);
    const auto config = Compile(g);
    const Trained trained = config.is_valid ? Train(entry, config, work) : Trained{};
    Check(config.is_valid && trained.metrics.terminal_status == "completed" && trained.metrics.train_accuracy > 0.9f,
          "a Flatten -> Dense and an LSTM read the same features and are added (" + ErrorsOf(config) + trained.error + " " +
              trained.metrics.terminal_reason + ")");
}

// One frame's bands in a sample: torch's [N, T, F], not its transpose.
void TestConv1DReadsFrames() {
    std::cout << "Conv1D reads a channel per band, over the frames\n";
    std::vector<float> steps(2 * 5 * 3), channels(2 * 3 * 5);
    for (size_t n = 0; n < 2; ++n)
        for (size_t t = 0; t < 5; ++t)
            for (size_t c = 0; c < 3; ++c) {
                const float v = static_cast<float>(n * 100 + t * 10 + c);
                steps[(n * 5 + t) * 3 + c] = v;
                channels[(n * 3 + c) * 5 + t] = v;
            }
    cyxwiz::SequenceChannelsLastModule from_frames;
    cyxwiz::SequenceRowsModule from_rows(5, 3);
    const auto a = from_frames.Forward(cyxwiz::Tensor({2, 5, 3}, steps.data()));
    const auto b = from_rows.Forward(cyxwiz::Tensor({2, 15}, channels.data()));
    Check(a.Shape() == b.Shape() && std::equal(a.ReadData<float>(), a.ReadData<float>() + a.NumElements(), b.ReadData<float>()),
          "a [frames, bands] sample and channel-major rows reach the convolution alike");
}

void TestDeviceWork(const Entry& entry, const fs::path& work) {
    std::cout << "where the features are computed\n";
    const auto config = Compile(AudioGraph("audio_training", {{T::Flatten, {}}, {T::Dense, kScores}}));
    const Trained trained = Train(entry, config, work);
    const std::string backend = cyxwiz::NeuralDevicePlatformName(cyxwiz::CaptureCurrentNeuralDeviceTarget().platform);
    std::string work_line;
    for (const auto& event : trained.trace.recent_events)
        if (event.stage == "AudioFeatures.Device") work_line = event.message;
    std::cout << "    " << work_line << "\n";
    Check(Has(work_line, "MelSpectrogram") && Has(work_line, "FFT size 256") && Has(work_line, " on " + backend + ":"),
          "the run's trace names the feature computation and the " + backend + " device it ran on");
    Check(Has(trained.trace.placement_summary, "audio_features:DataPreparation.MelSpectrogram=arrayfire_" + backend),
          "the placement plan places it on the run's device");
    uint64_t waveforms = 0, others = 0;
    for (const auto& group : trained.trace.host_upload_groups) {
        if (group.category != "AudioDatasetBatcher" || group.operation == "labels") continue;
        (group.operation == "waveforms" ? waveforms : others) += group.event_count;
    }
    uint64_t reads = 0;
    for (const auto& group : trained.trace.arrayfire_host_sync_groups)
        if (Has(group.operation, "AudioProcessing") || Has(group.operation, "GetRowMajorFlatArray")) reads += group.event_count;
    // 12 Train clips in batches of 4 for 6 epochs, 6 Validation clips after
    // each, 6 Test clips at the end.
    Check(waveforms == 6 * 3 + 6 * 2 + 2 && others == 0 && reads == 0,
          "each batch uploads its waveforms once, uploads no features and reads nothing back (" + std::to_string(waveforms) +
              " waveform uploads, " + std::to_string(others) + " others, " + std::to_string(reads) + " reads)");

    // A batch comes back evaluated: no graph of pending work is carried on.
    cyxwiz::AudioDatasetBatcher batcher(entry, config.audio_preprocessing, 4, {1.0f, 0.0f, 0.0f, false, 1}, false, 0, 1);
    batcher.SetRoleTransform(cyxwiz::test::ClassIndexTargets());
    const auto batch = batcher.GetNextBatch();
    Check(batch.data.Shape() == std::vector<size_t>({4, kFrames, kMels}), "a batch is [clips, frames, bands]");
}

void TestRefusals(const Entry& entry, const fs::path& work) {
    std::cout << "refused before training\n";
    const Layers head = {{T::Flatten, {}}, {T::Dense, kScores}};
    // 2000 samples: more than half of n_fft must be there to mirror.
    const auto longest = Compile(AudioGraph("audio_training", head, {{"n_fft", "3998"}}));
    Check(longest.is_valid && longest.input_shape == std::vector<size_t>({kFrames, kMels}),
          "n_fft 3998 takes clips of 2000 samples (" + ErrorsOf(longest) + ")");
    const Trained fits = Train(entry, longest, work);
    Check(fits.metrics.terminal_status == "completed", "and trains on them (" + fits.error + fits.metrics.terminal_reason + ")");
    const auto too_short = Compile(AudioGraph("audio_training", head, {{"n_fft", "4000"}}));
    const std::string why = ErrorsOf(too_short);
    Check(!too_short.is_valid && Has(why, "[Features]") && Has(why, "2000 samples long at 8000 Hz") && Has(why, "n_fft 4000") &&
              Has(why, "Length on the Data Input"),
          "n_fft 4000 is refused at compile: " + why);
    std::string error;
    auto unchecked = longest;
    unchecked.audio_preprocessing.n_fft = 4000;
    const bool made = cyxwiz::AudioTrainingRecipe(entry).make(unchecked, 4, error) != nullptr;
    Check(!made && Has(error, "n_fft 4000"), "and by the run itself: " + error);
    const auto coefficients = Compile(AudioGraph("audio_training", head, {{"n_mfcc", "13"}}, T::MFCC));
    Check(!coefficients.is_valid && Has(ErrorsOf(coefficients), "n_mfcc (13) must not be more than n_mels (12)"),
          "more coefficients than mel bands: " + ErrorsOf(coefficients));
    for (const auto& [type, name] : {std::pair{T::Dense, "Dense"}, {T::BatchNorm, "Batch Norm"}}) {
        Layers layers = {{T::ReLU, {}}, {type, {{"units", "8"}}}, {T::Dense, kScores}};
        const auto config = Compile(AudioGraph("audio_training", layers));
        Check(!config.is_valid && Has(ErrorsOf(config), "[Layer 2]") && Has(ErrorsOf(config), "put a Flatten before it"),
              std::string(name) + " straight on the features: " + ErrorsOf(config));
    }
    const auto turned = Compile(AudioGraph("audio_training", {{T::Reshape, {{"shape", "12,16,1"}}}, {T::Conv2D, {{"filters", "4"}}},
                                                              {T::Flatten, {}}, {T::Dense, kScores}}));
    const bool warned = std::any_of(turned.issues.begin(), turned.issues.end(), [](const cyxwiz::ValidationIssue& issue) {
        return issue.level == cyxwiz::IssueLevel::Warning && Has(issue.message, "Use 16,12,1");
    });
    Check(turned.is_valid && warned, "a Reshape to bands x frames is warned about, with the shape to use");
}

void TestOtherReaders(const Entry& entry, const fs::path& work) {
    std::cout << "Run Test, Local Debug and the synthetic sample\n";
    const Graph graph = AudioGraph("audio_training", {{T::LSTM, {{"hidden_size", "8"}}}, {T::Dense, kScores}});
    const auto config = Compile(graph);
    const Trained trained = Train(entry, config, work);
    cyxwiz::TestExecutor tester(config, cyxwiz::AudioTrainingRecipe(entry).make_test);
    tester.SetModel(trained.model);
    if (trained.run) tester.SetTrainedRun(*trained.run);
    tester.Test(4);
    const auto tested = tester.GetMetrics();
    Check(tested.is_complete && tested.total_samples == 6 &&
              std::fabs(tested.test_accuracy - trained.metrics.test_accuracy) < 1e-6f,
          "Run Test scores the 6 test clips as the run did (" + std::to_string(tested.test_accuracy) + ", the run " +
              std::to_string(trained.metrics.test_accuracy) + ")");

    cyxwiz::TrainingConfiguration debug = config;
    cyxwiz::DebugSampleRequest request;
    request.index = 3;
    request.nodes = &graph.nodes;
    request.links = &graph.links;
    const auto sample = cyxwiz::MakeDebugSample(debug, request);
    Check(sample.ok() && sample.features.Shape() == std::vector<size_t>({1, kFrames, kMels}) &&
              debug.input_shape == std::vector<size_t>({kFrames, kMels}),
          "Local Debug picks a clip as [1, frames, bands] (" + sample.unavailable + ")");
    for (const bool synthetic : {false, true}) {
        cyxwiz::DebugExecutor debugger(debug);
        if (!synthetic) debugger.SetInputSample(sample.features, sample.labels, sample.description, sample.label_policy);
        const auto result = debugger.Run();
        Check(result.failure_summary.empty(), std::string("Local Debug runs ") + (synthetic ? "a synthetic sample" : "the clip") +
                                                  " through the model (" + result.failure_summary + ")");
    }
}

// Silence and one long clip among short ones.
void TestUnusualClips(const fs::path& root) {
    std::cout << "unusual clips\n";
    const fs::path folder = root / "unusual";
    cyxwiz::test::WriteAudio(folder / "a" / "silence.wav", cyxwiz::test::kWav, kRate, std::vector<float>(2000, 0.0f));
    cyxwiz::test::WriteAudio(folder / "b" / "tone.wav", cyxwiz::test::kWav, kRate, cyxwiz::test::Tone(2000, 500.0, kRate));
    cyxwiz::test::WriteAudio(folder / "b" / "click.wav", cyxwiz::test::kWav, 4000, {0.5f});  // one sample, resampled
    Entry entry;
    entry.folder_path = folder;
    entry.target_sr = kRate;
    entry.max_duration = kSeconds;
    cyxwiz::LoadAudioManifest(entry);
    cyxwiz::AudioPreprocessingConfig settings;
    settings.has_feature_node = true;
    settings.n_fft = 256;
    settings.hop_length = 128;
    settings.n_mels = static_cast<int>(kMels);
    settings.n_mfcc = 5;
    for (const auto type : {cyxwiz::AudioFeatureType::Spectrogram, cyxwiz::AudioFeatureType::MelSpectrogram,
                            cyxwiz::AudioFeatureType::MFCC}) {
        settings.feature_type = type;
        const auto read = [&](const std::vector<size_t>& rows) {
            cyxwiz::AudioDatasetBatcher batcher(entry, settings, 4, {1.0f, 0.0f, 0.0f, false, 1}, false, 0, 1);
            batcher.SetRoleTransform(cyxwiz::test::ClassIndexTargets());
            const auto batch = batcher.GetSourceSamples(rows);
            const float* v = batch->data.ReadData<float>();
            return std::vector<float>(v, v + batch->data.NumElements());
        };
        const auto together = read({0, 1, 2});
        const size_t per_clip = together.size() / 3;
        bool finite = true, silent_zero = true, alone_same = true;
        for (const float v : together) finite = finite && std::isfinite(v);
        for (size_t row = 0; row < 3; ++row) {
            const auto alone = read({row});
            for (size_t i = 0; i < per_clip; ++i)
                alone_same = alone_same && std::fabs(alone[i] - together[row * per_clip + i]) < 1e-5f;
        }
        // A clip of silence has one value everywhere (but the MFCC's first
        // coefficient), so no spread to divide by.
        if (type != cyxwiz::AudioFeatureType::MFCC)
            for (size_t i = 0; i < per_clip; ++i) silent_zero = silent_zero && std::fabs(together[i]) < 1e-4f;
        Check(finite && silent_zero && alone_same,
              std::string(cyxwiz::AudioFeatureName(type)) + ": silence gives finite values, and a clip's features do not "
              "depend on its batch");
    }
}

}  // namespace

int main() {
    if (!cyxwiz::test::BeginTrainingOracleTest("test_audio_training")) return 1;
    const fs::path root = fs::temp_directory_path() /
                          ("cyxwiz_audio_training_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    (void)cyxwiz::loaders::All();  // the loaders install the compiler's dataset hooks
    try {
        const Entry entry = WriteClips(root / "tones");
        cyxwiz::DataRegistry::Instance().RegisterAudioDataset("audio_training", entry);
        TestConv1DReadsFrames();
        TestUnusualClips(root);
        TestEveryLayoutTrains(entry, root);
        TestDeviceWork(entry, root);
        TestRefusals(entry, root);
        TestOtherReaders(entry, root);
        cyxwiz::DataRegistry::Instance().UnregisterAudioDataset("audio_training");
    } catch (const std::exception& e) {
        Check(false, std::string("threw: ") + e.what());
    }
    const std::string device = cyxwiz::test::TrainingDeviceProblem();
    Check(device.empty(), "every run stayed on the test device " + device);
    std::error_code ignored;
    fs::remove_all(root, ignored);
    if (failures > 0) {
        std::cerr << failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "Audio training passed\n";
    return 0;
}
