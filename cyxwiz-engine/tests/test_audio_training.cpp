// Audio graphs from the Data Input to a trained model: the features are
// computed on the run's device from one upload of the waveforms, the model
// reads them as [frames, bins] samples in every layout it has (Flatten, Conv1D,
// recurrent, Transformer, an image through a Reshape, branches), and what
// cannot work is refused before training: clips too short for the node's FFT
// size, a Dense or a Batch Norm straight on the features, two feature nodes.
// Every option of the Spectrogram, Mel Spectrogram and MFCC nodes gives
// torchaudio's values, through a compiled graph. Run Test, Local Debug and the
// synthetic sample read the same layout. With no feature node the raw
// waveform learns the tones through a strided Conv1D.
// Runs on the device CYXWIZ_TEST_ARRAYFIRE_BACKEND asks for, Strict.

#include "audio_graph_test_util.h"
#include "role_transform_test_util.h"

#include "../src/core/audio_dataset_batcher.h"
#include "../src/core/debug_executor.h"
#include "../src/core/debug_sample_source.h"
#include "../src/core/audio_features.h"
#include "../src/core/execution_placement_plan.h"
#include "../src/core/graph_document.h"
#include "../src/core/node_metadata_registry.h"
#include "../src/core/spatial_head_module.h"
#include "../src/core/synthetic_batch.h"
#include "../src/core/test_executor.h"
#include "../src/gui/loaders/data_loader.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <arrayfire.h>
#include <nlohmann/json.hpp>

using namespace cyxwiz::test::audio_graph;

namespace {

int failures = 0;

void Check(bool condition, const std::string& message) {
    std::printf("  %s %s\n", condition ? "ok  " : "FAIL", message.c_str());
    std::fflush(stdout);
    if (!condition) ++failures;
}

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
        // Pooled over the frames (TOFIX251 251.10a): each band's mean and std,
        // or its maximum, then a Dense.
        {"Global Avg Pool (mean + std) -> Dense", {{T::GlobalAvgPool, {{"statistics", "mean_std"}}}, {T::Dense, kScores}}},
        {"Global Max Pool -> Dense", {{T::GlobalMaxPool, {}}, {T::Dense, kScores}}},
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
        auto config = Compile(AudioGraph("audio_training", layers));
        // Global Max Pool -> Dense is a linear model on 12 inputs: Adam at
        // 0.02 moves each weight about 0.02 a step, and the 18 steps of 6
        // epochs only take its loss from 2.0 to 1.3 (mean + std has 24 inputs
        // and gets there); 20 epochs give it the steps.
        if (layers.front().first == T::GlobalMaxPool) config.epochs = 20;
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
        if (node.type == T::Normalize) features = node.id;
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

// The raw waveform (TOFIX251 251.10d): with no feature node the three tones'
// samples, [2000, 1] a clip, go through a strided Conv1D (a learned filter
// bank), a Batch Norm inside the section and a global pool, and the model
// learns the tones. Catches: a waveform batch that is not the clip's samples
// in time order (zeros, [1, samples], the batch's clips mixed), a section
// Batch Norm whose statistics or gradient are wrong enough to stop learning.
void TestWaveformLearns(const Entry& entry, const fs::path& work) {
    std::cout << "the raw waveform learns the tones\n";
    auto config = Compile(WaveformGraph("audio_training",
                                        {{T::Conv1D, {{"filters", "8"}, {"kernel_size", "64"}, {"stride", "16"},
                                                      {"padding", "valid"}}},
                                         {T::BatchNorm, {}},
                                         {T::ReLU, {}},
                                         {T::GlobalAvgPool, {}},
                                         {T::Dense, kScores}}));
    const size_t samples = static_cast<size_t>(kRate * kSeconds);
    Check(config.is_valid && config.input_shape == std::vector<size_t>({samples, 1}),
          "Conv1D -> Batch Norm -> ReLU -> Global Avg Pool -> Dense compiles on [2000, 1] samples (" + ErrorsOf(config) +
              ")");
    if (!config.is_valid) return;
    config.epochs = 30;  // 90 Adam steps of 4 clips; Train fixes the model and loader seeds
    const auto start = std::chrono::steady_clock::now();
    const Trained trained = Train(entry, config, work);
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    std::printf("    raw waveform: loss %.3f -> %.3f, train accuracy %.2f, %d epochs in %.1f s\n",
                trained.metrics.loss_history.empty() ? -1.0f : trained.metrics.loss_history.front(),
                trained.metrics.train_loss, trained.metrics.train_accuracy, config.epochs, seconds);
    Check(trained.error.empty() && trained.metrics.terminal_status == "completed" &&
              trained.metrics.train_accuracy > 0.9f,
          "the raw waveform through a strided Conv1D learns the three tones (" + trained.error + " " +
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
    uint64_t rows = 0, resident = 0, others = 0;
    for (const auto& group : trained.trace.host_upload_groups) {
        if (group.category != "AudioDatasetBatcher" || group.operation == "labels") continue;
        (group.operation == "row positions" ? rows : group.operation == "prepared audio" ? resident : others) +=
            group.event_count;
    }
    uint64_t reads = 0;
    for (const auto& group : trained.trace.arrayfire_host_sync_groups)
        if (Has(group.operation, "AudioProcessing") || Has(group.operation, "GetRowMajorFlatArray")) reads += group.event_count;
    // 12 Train clips in batches of 4 for 6 epochs, 6 Validation clips after
    // each, 6 Test clips at the end. On a GPU the prepared features go up
    // once and stay (they fit the budget), each batch uploading only its rows'
    // places; on ArrayFire's CPU backend each batch is copied from the file.
    const uint64_t batches = 6 * 3 + 6 * 2 + 2;
    const bool cpu = af::getActiveBackend() == AF_BACKEND_CPU;
    Check((cpu ? resident == 0 && rows == 0 && others == batches : resident == 1 && rows == batches && others == 0) &&
              reads == 0,
          std::string(cpu ? "each batch is copied from the prepared set" : "the prepared features go up once, each batch "
                                                                           "uploads only its rows' places") +
              " and nothing is read back (" + std::to_string(resident) + " set uploads, " + std::to_string(rows) +
              " row uploads, " + std::to_string(others) + " batch uploads, " + std::to_string(reads) + " reads)");

    // A batch comes back evaluated: no graph of pending work is carried on.
    cyxwiz::AudioDatasetBatcher batcher(entry, config.audio_preprocessing, 4, {1.0f, 0.0f, 0.0f, false, 1}, false, 1);
    batcher.SetRoleTransform(cyxwiz::test::ClassIndexTargets());
    const auto batch = batcher.GetNextBatch();
    Check(batch.data.Shape() == std::vector<size_t>({4, kFrames, kMels}), "a batch is [clips, frames, bands]");
    Check(!batch.HasFields() && batch.HasLengths(), "a batch of labelled clips has one input and no named fields");
}

// The feature node alone, as it is dropped on the canvas, with `changed`.
gui::MLNode FeatureNode(T type, const Params& changed) {
    int node_id = 1, pin_id = 1;
    gui::MLNode node = gui::CreateGraphNode(type, "Features", node_id, pin_id);
    for (const auto& [key, value] : changed) node.parameters[key] = value;
    return node;
}

// What each option gives is torchaudio's (audio_nodes_torchaudio.json), with
// the parameters as the graph saves them and the compiler reads them. Before
// the spec came from the node, a Mel Spectrogram gave the natural log of the
// magnitude whatever its settings said.
void TestNodeOptions() {
    std::cout << "every option of the feature nodes vs torchaudio\n";
    std::ifstream in(fs::path(CYXWIZ_SOURCE_ROOT) / "cyxwiz-engine/tests/computation_truth/fixtures/audio_nodes_torchaudio.json");
    if (!in) throw std::runtime_error("cannot open the fixture audio_nodes_torchaudio.json");
    const nlohmann::json fixture = nlohmann::json::parse(in);
    const size_t samples = fixture.at("samples").get<size_t>(), clips = fixture.at("clips").size();
    std::vector<float> waves;
    for (const auto& clip : fixture.at("clips"))
        for (const auto& v : clip) waves.push_back(v.get<float>());
    const cyxwiz::Tensor batch({clips, samples}, waves.data());
    for (const auto& c : fixture.at("cases")) {
        const std::string name = c.at("name").get<std::string>(), type = c.at("node").get<std::string>();
        const T node_type = type == "Spectrogram" ? T::Spectrogram : type == "MFCC" ? T::MFCC : T::MelSpectrogram;
        Graph graph = AudioGraph("audio_training", {{T::Flatten, {}}, {T::Dense, kScores}}, {}, node_type);
        for (auto& node : graph.nodes)
            if (node.type == node_type) node.parameters = FeatureNode(node_type, c.at("parameters").get<Params>()).parameters;
        const auto config = Compile(graph);
        if (!config.is_valid) {
            Check(false, name + ": compiles (" + ErrorsOf(config) + ")");
            continue;
        }
        std::vector<int32_t> frames;
        const af::array features =
            cyxwiz::ComputeAudioFeatures(batch, std::vector<int32_t>(clips, static_cast<int32_t>(samples)),
                                         fixture.at("sample_rate").get<int>(), config.audio_preprocessing, frames);
        const auto expected = c.at("out").get<std::vector<double>>();
        const bool shaped = features.dims(0) == c.at("bins").get<dim_t>() && features.dims(1) == c.at("frames").get<dim_t>() &&
                            features.dims(2) == static_cast<dim_t>(clips);
        double worst = 0.0, largest = 0.0;
        if (shaped) {
            std::vector<float> values(static_cast<size_t>(features.elements()));
            features.host(values.data());
            for (size_t i = 0; i < values.size(); ++i) {
                worst = std::max(worst, std::fabs(values[i] - expected[i]));
                largest = std::max(largest, std::fabs(expected[i]));
            }
        }
        const double tolerance = node_type == T::MFCC ? 1e-3 : 1e-4;  // of the largest value, as test_oracle_audio_dsp
        std::printf("    %-55s error %.2e\n", name.c_str(), shaped ? worst / largest : -1.0);
        Check(shaped && worst <= tolerance * largest, name + ": torchaudio's values");
    }
}

void TestNodeParameters() {
    std::cout << "the nodes' parameters\n";
    for (const T type : {T::Spectrogram, T::MelSpectrogram, T::MFCC}) {
        const auto* metadata = cyxwiz::NodeMetadataRegistry::Instance().GetMetadata(type);
        Check(metadata != nullptr && !metadata->parameters.empty(), "the node is registered");
        if (!metadata) continue;
        const std::string name = metadata->name;
        // A node that holds none of them (an older graph's) is the node as it is dropped.
        cyxwiz::AudioPreprocessingConfig dropped, empty;
        gui::MLNode bare = FeatureNode(type, {});
        const std::string dropped_error = cyxwiz::ReadAudioFeatureNode(bare, dropped);
        bare.parameters = {{"log_scale", "true"}};
        const std::string empty_error = cyxwiz::ReadAudioFeatureNode(bare, empty);
        const auto same = [](const cyxwiz::audio::AudioFeatureSpec& a, const cyxwiz::audio::AudioFeatureSpec& b) {
            return a.n_fft == b.n_fft && a.win_length == b.win_length && a.hop_length == b.hop_length && a.window == b.window &&
                   a.center == b.center && a.pad_mode == b.pad_mode && a.power == b.power && a.n_mels == b.n_mels &&
                   a.f_min == b.f_min && a.f_max == b.f_max && a.mel_scale == b.mel_scale && a.mel_norm == b.mel_norm &&
                   a.scale == b.scale && a.floor == b.floor && a.top_db == b.top_db && a.n_mfcc == b.n_mfcc;
        };
        Check(dropped_error.empty() && empty_error.empty() && same(dropped.spec, empty.spec),
              name + ": a missing parameter takes the default Properties shows (" + dropped_error + empty_error + ")");
        std::string refused, accepted;
        for (const auto& parameter : metadata->parameters) {
            cyxwiz::AudioPreprocessingConfig config;
            for (const auto& choice : parameter.enum_values) {
                const std::string error = cyxwiz::ReadAudioFeatureNode(FeatureNode(type, {{parameter.name, choice}}), config);
                if (!error.empty()) refused += parameter.name + "=" + choice + " (" + error + ") ";
            }
            // PCEN's numbers are read with PCEN only.
            Params wrong{{parameter.name, "12 apples"}};
            if (parameter.name.rfind("pcen_", 0) == 0) wrong["scale"] = "pcen";
            const std::string error = cyxwiz::ReadAudioFeatureNode(FeatureNode(type, wrong), config);
            if (!Has(error, parameter.name) || !Has(error, "'12 apples'")) accepted += parameter.name + " ";
        }
        Check(refused.empty(), name + ": every choice Properties offers is read: " + refused);
        Check(accepted.empty(), name + ": a value that is none is refused by its parameter's name: " + accepted);
    }
    const Layers head = {{T::Flatten, {}}, {T::Dense, kScores}};
    const auto bad = Compile(AudioGraph("audio_training", head, {{"scale", "loud"}}));
    Check(!bad.is_valid && Has(ErrorsOf(bad), "'Features': scale must be linear, log, db or pcen, not 'loud'"),
          "the compile names it: " + ErrorsOf(bad));
    const auto linear = Compile(AudioGraph("audio_training", head, {{"scale", "linear"}, {"n_mfcc", "5"}}, T::MFCC));
    Check(!linear.is_valid && Has(ErrorsOf(linear), "db or log for MFCC"), "an MFCC of linear mels: " + ErrorsOf(linear));
}

// The Audio Augmentation node (TOFIX251 251.9): read from its parameters, refused
// with the parameter's name, one per graph.
void TestAugmentationNode() {
    std::cout << "the Audio Augmentation node\n";
    // Data Loader -> one Augmentation node per `params` -> the feature node.
    const auto augmented = [](const std::vector<Params>& nodes) {
        Graph g = AudioGraph("audio_training", {{T::Flatten, {}}, {T::Dense, kScores}});
        const ::gui::NodeLink feed = g.links.at(2);  // Loader -> Features
        g.links.erase(g.links.begin() + 2);
        int last = feed.from_node;
        for (size_t i = 0; i < nodes.size(); ++i) {
            const int node = g.Add(T::AudioAugmentation, "Augment " + std::to_string(i + 1), nodes[i]);
            g.Link(last, node);
            last = node;
        }
        g.Link(last, feed.to_node);
        return g;
    };
    const auto one = Compile(augmented({{}}));
    const cyxwiz::AudioAugmentationSpec defaults;
    const auto& spec = one.audio_preprocessing.augmentation;
    Check(one.is_valid && one.audio_preprocessing.has_augmentation && spec.gain_probability == defaults.gain_probability &&
              spec.snr_min_db == defaults.snr_min_db && spec.time_mask_frames == defaults.time_mask_frames,
          "a graph with the node compiles with its defaults: " + ErrorsOf(one));
    const auto set = Compile(augmented({{{"snr_min_db", "-5"}, {"snr_max_db", "0"}, {"freq_masks", "3"}}}));
    Check(set.is_valid && set.audio_preprocessing.augmentation.snr_min_db == -5.0f &&
              set.audio_preprocessing.augmentation.freq_masks == 3,
          "the node's settings reach the run: " + ErrorsOf(set));
    for (const auto& [params, said] :
         {std::pair<Params, std::string>{{{"gain_probability", "1.5"}}, "gain_probability must be a probability from 0 to 1, not '1.5'"},
          {{{"snr_min_db", "40"}, {"snr_max_db", "30"}}, "snr_min_db must be at most snr_max_db (30), not '40'"},
          {{{"time_masks", "11"}}, "time_masks must be at most 10, not '11'"},
          {{{"freq_mask_bins", "0"}}, "freq_mask_bins must be a whole number, 1 or more, not '0'"}}) {
        const auto refused = Compile(augmented({params}));
        Check(!refused.is_valid && Has(ErrorsOf(refused), said), "refused: " + said + " (" + ErrorsOf(refused) + ")");
    }
    const auto* metadata = cyxwiz::NodeMetadataRegistry::Instance().GetMetadata(T::AudioAugmentation);
    std::string accepted;
    for (const auto& parameter : metadata ? metadata->parameters : std::vector<cyxwiz::ParameterDefinition>{}) {
        cyxwiz::AudioPreprocessingConfig config;
        gui::MLNode node = FeatureNode(T::AudioAugmentation, {{parameter.name, "12 apples"}});
        const std::string error = cyxwiz::ReadAudioAugmentationNode(node, config);
        if (!Has(error, parameter.name) || !Has(error, "'12 apples'")) accepted += parameter.name + " ";
        node.parameters = {{parameter.name, parameter.default_value}};
        if (!cyxwiz::ReadAudioAugmentationNode(node, config).empty()) accepted += parameter.name + "(default) ";
    }
    Check(metadata && accepted.empty(), "every parameter reads its default and refuses a value that is none: " + accepted);
    // A saved node of the earlier Engine (noise_level, time_stretch,
    // pitch_shift) is refused when the graph opens; today's opens.
    for (const bool earlier : {true, false}) {
        const nlohmann::json saved = {
            {"nodes", nlohmann::json::array({{{"id", 1}, {"type", static_cast<int>(T::AudioAugmentation)}, {"name", "Noise"},
                                              {"parameters", earlier ? nlohmann::json{{"noise_level", "0.05"}}
                                                                     : nlohmann::json{{"gain_probability", "0.5"}}}}})},
            {"links", nlohmann::json::array()}};
        cyxwiz::GraphDocument graph;
        std::string error;
        const bool opened = cyxwiz::ParseGraphDocument(saved.dump(), graph, error);
        Check(earlier ? !opened && Has(error, "add a new Audio Augmentation node") : opened,
              earlier ? "an Audio Augmentation node holding noise_level is refused: " + error
                      : "an Audio Augmentation node of this Engine opens: " + error);
    }
    const auto two = Compile(augmented({{}, {}}));
    Check(!two.is_valid && Has(ErrorsOf(two), "'Augment 2': the graph has another Audio Augmentation node"),
          "a second Audio Augmentation node is refused: " + ErrorsOf(two));
    // Masks write 0, the mean after a centring Normalize; without one, 0 is a
    // loud dB / log / MFCC value: a warning (the graph still compiles).
    const auto masks_warning = [](const std::string& scale, const std::string& statistics, T type, bool masks) {
        Graph g = AudioGraph("audio_training", {{T::Flatten, {}}, {T::Dense, kScores}}, {{"scale", scale}}, type, statistics);
        const ::gui::NodeLink feed = g.links.at(2);  // Loader -> Features
        g.links.erase(g.links.begin() + 2);
        const int node = g.Add(T::AudioAugmentation, "Augment",
                               {{"freq_mask_probability", masks ? "0.5" : "0"}, {"time_mask_probability", masks ? "0.5" : "0"}});
        g.Link(feed.from_node, node);
        g.Link(node, feed.to_node);
        const auto config = Compile(g);
        std::string warning;
        for (const auto& issue : config.issues)
            if (issue.level == cyxwiz::IssueLevel::Warning && Has(issue.message, "masks set the features to 0"))
                warning = "[" + issue.node_name + "] " + issue.message;
        return std::pair{config.is_valid, warning};
    };
    const auto [db_valid, db_warning] = masks_warning("db", "", T::MelSpectrogram, true);
    Check(db_valid && Has(db_warning, "[Augment]") && Has(db_warning, "For dB features 0 is not silence") &&
              Has(db_warning, "add a Normalize with per-clip or per-bin statistics"),
          "masks on dB features without a Normalize: a warning naming the node and what to do: " + db_warning);
    Check(Has(masks_warning("log", "same", T::MelSpectrogram, true).second, "For log features"),
          "a Normalize with fixed statistics does not centre them: the warning too");
    Check(Has(masks_warning("db", "", T::MFCC, true).second, "For MFCC features"), "MFCC without a Normalize: the warning");
    for (const auto& [scale, statistics, masks, why] :
         {std::tuple<std::string, std::string, bool, std::string>{"db", "per_clip", true, "after a per-clip Normalize"},
          {"db", "per_bin", true, "after a per-bin Normalize"},
          {"linear", "", true, "on linear features (0 is silence)"},
          {"db", "", false, "with both mask probabilities 0"}})
        Check(masks_warning(scale, statistics, T::MelSpectrogram, masks).second.empty(), "no warning " + why);
}

void TestTwoFeatureNodes() {
    std::cout << "one feature node\n";
    const Params coefficients = {{"n_fft", "256"}, {"hop_length", "128"}, {"n_mels", "12"}, {"n_mfcc", "5"}};
    // The second used to replace the first without a word.
    const auto chained = Compile(AudioGraph("audio_training", {{T::MFCC, coefficients}, {T::Flatten, {}}, {T::Dense, kScores}}));
    Check(!chained.is_valid && Has(ErrorsOf(chained), "'Layer 1' and 'Features' both turn the clips into features"),
          "a Mel Spectrogram into an MFCC is refused: " + ErrorsOf(chained));
    Graph g = AudioGraph("audio_training", {{T::Flatten, {}}, {T::Dense, {{"units", "8"}}}, {T::Add, {}}, {T::Dense, kScores}});
    int loader = 0, add = 0;
    for (const auto& node : g.nodes) {
        if (node.type == T::DataLoader) loader = node.id;
        if (node.type == T::Add) add = node.id;
    }
    const int other = g.Add(T::MFCC, "Coefficients", coefficients), flat = g.Add(T::Flatten, "Flat"),
              dense = g.Add(T::Dense, "Narrow", {{"units", "8"}});
    g.Link(loader, other);
    g.Link(other, flat);
    g.Link(flat, dense);
    g.Link(dense, add, 0, 1);
    const auto branched = Compile(g);
    Check(!branched.is_valid && Has(ErrorsOf(branched), "both turn the clips into features"),
          "and on two branches: " + ErrorsOf(branched));
}

// More mels than the FFT can tell apart: the compile says how many bands are
// empty, and they are the ones that never change.
void TestEmptyMelBands() {
    std::cout << "mel bands without a frequency\n";
    const Layers head = {{T::Flatten, {}}, {T::Dense, kScores}};
    const auto warning = [&](const Params& feature, T type = T::MelSpectrogram) {
        const auto config = Compile(AudioGraph("audio_training", head, feature, type));
        std::string text = config.is_valid ? "" : "INVALID " + ErrorsOf(config);
        for (const auto& issue : config.issues)
            if (issue.level == cyxwiz::IssueLevel::Warning && Has(issue.message, "no frequency")) text += issue.message;
        return text;
    };
    Check(warning({}).empty(), "12 bands of n_fft 256 all hold one " + warning({}));
    const std::string many = warning({{"n_mels", "128"}});
    cyxwiz::audio::AudioFeatureSpec spec;
    spec.sample_rate = kRate;
    spec.n_fft = 256;
    spec.n_mels = 128;
    const int zero = af::count<int>(af::max(cyxwiz::audio::MelFilterbank(spec), 0) == 0.0f);
    Check(zero > 0 && many.rfind(std::to_string(zero) + " of the 128 mel bands hold no frequency: n_fft 256 at 8000 Hz", 0) == 0 &&
              Has(many, "use fewer mels or a larger n_fft"),
          "128 bands: " + many);
    Check(!warning({{"n_mels", "128"}, {"n_mfcc", "13"}}, T::MFCC).empty(), "an MFCC's too");
    Check(warning({{"n_mels", "128"}}, T::Spectrogram).empty(), "a Spectrogram has none");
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
    unchecked.audio_preprocessing.spec.n_fft = 4000;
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
    settings.spec.n_fft = 256;
    settings.spec.hop_length = 128;
    settings.spec.n_mels = static_cast<int>(kMels);
    settings.spec.n_mfcc = 5;
    settings.spec.scale = cyxwiz::audio::FeatureScale::Decibel;
    for (const auto type : {cyxwiz::AudioFeatureType::Spectrogram, cyxwiz::AudioFeatureType::MelSpectrogram,
                            cyxwiz::AudioFeatureType::MFCC}) {
        settings.feature_type = type;
        const auto read = [&](const std::vector<size_t>& rows) {
            cyxwiz::AudioDatasetBatcher batcher(entry, settings, 4, {1.0f, 0.0f, 0.0f, false, 1}, false, 1);
            cyxwiz::RoleTransform transform = cyxwiz::test::ClassIndexTargets();
            transform.normalize = true;
            transform.statistics = "per_clip";  // Normalize, each clip by its own frames
            batcher.SetRoleTransform(transform);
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
        TestNodeOptions();
        TestNodeParameters();
        TestTwoFeatureNodes();
        TestAugmentationNode();
        TestEmptyMelBands();
        TestUnusualClips(root);
        TestEveryLayoutTrains(entry, root);
        TestWaveformLearns(entry, root);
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
