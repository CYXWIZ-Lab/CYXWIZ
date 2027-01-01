// A saved sound model opens where its recordings are not loaded: the package and
// the checkpoint give the model back, weights and scores, from the graph alone,
// and the PyTorch export writes what it writes with them loaded. The values a
// frame has follow from the feature node's settings; how many frames a recording
// has does not, so a model that needs that number is refused, unless its package
// keeps the shape its training fed it.
//
// Runs on the device CYXWIZ_TEST_ARRAYFIRE_BACKEND asks for.

#include "matching_pairs_run_test_util.h"
#include "noise_removal_graph_test_util.h"
#include "speaker_graph_test_util.h"

#include "../src/core/audio_dataset_batcher.h"
#include "../src/core/code_export.h"
#include "../src/core/loaded_model.h"
#include "../src/core/model_builder.h"
#include "../src/core/model_exporter.h"
#include "../src/core/model_graph_compile.h"
#include "../src/core/model_importer.h"
#include "../src/core/speaker_layers.h"
#include "../src/core/training_checkpoint.h"
#include "../src/core/training_export_metadata.h"
#include "../src/core/training_pass.h"

#include <cyxwiz/optimizer.h>

#include <arrayfire.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <map>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
namespace clips = cyxwiz::test::audio_graph;
namespace noise = cyxwiz::test::noise_graph;
namespace paired = cyxwiz::test::paired_graph;
namespace runs = cyxwiz::test::pair_runs;
namespace speaker = cyxwiz::test::speaker_graph;
using cyxwiz::TrainingConfiguration;
using Clips = cyxwiz::DataRegistry::AudioDatasetEntry;
using runs::Weights;
using Graph = paired::Graph;
using T = gui::NodeType;

namespace {

int failures = 0;

void Check(bool condition, const std::string& message) {
    std::printf("  %s %s\n", condition ? "ok  " : "FAIL", message.c_str());
    std::fflush(stdout);
    if (!condition) ++failures;
}

Graph Same(const clips::Graph& graph) {
    Graph same;
    same.nodes = graph.nodes;
    same.links = graph.links;
    return same;
}

using Scores = std::vector<std::vector<float>>;

Scores ScoresOf(cyxwiz::IExecutableModel& model, const TrainingConfiguration& config,
                const cyxwiz::TrainingStepInput& step) {
    model.SetTraining(false);
    Scores out = {runs::Floats(cyxwiz::ForwardStep(model, config, step))};
    for (size_t head = 0; model.HeadCount() > 1 && head < model.HeadCount(); ++head)
        out.push_back(runs::Floats(model.Prediction(head)));
    return out;
}

// A set of clips, or a table whose column names its sounds.
struct Set {
    Clips clips;
    fs::path table;  // empty: the clips
};

// The set is loaded as `name` while this lives.
class Loaded {
public:
    Loaded(const std::string& name, const Set& set) : name_(name) {
        if (!set.table.empty()) table_.emplace(name, set.table);
        else cyxwiz::DataRegistry::Instance().RegisterAudioDataset(name, set.clips);
    }
    ~Loaded() {
        if (!table_) cyxwiz::DataRegistry::Instance().UnregisterAudioDataset(name_);
    }
    Loaded(const Loaded&) = delete;
    Loaded& operator=(const Loaded&) = delete;

private:
    const std::string name_;
    std::optional<cyxwiz::test::LoadedTable> table_;
};

// The batches a run of `config` reads, with what it fits on the Train part.
std::shared_ptr<cyxwiz::IBatcher> BatcherOf(const Set& set, const TrainingConfiguration& config) {
    if (!set.table.empty()) return runs::PairsBatcher(config, 4);
    std::shared_ptr<const cyxwiz::LabelPolicy> labels;
    auto batcher = cyxwiz::MakeAudioTrainingBatcher(set.clips, config, 4, cyxwiz::AudioTrainingSplit(config), &labels);
    batcher->PrepareFittedSteps({}, true);
    batcher->PrepareData();
    return batcher;
}

// The STFT loss's line apart: it holds the recordings' sample rate, and asks for
// it where they are not loaded.
std::string PyTorchOf(const Graph& graph) {
    cyxwiz::CodeExportOptions options;
    options.timestamp = false;
    std::istringstream code(cyxwiz::ExportGraphCode(graph.nodes, graph.links, cyxwiz::CodeFramework::PyTorch, options).code);
    std::string kept, line;
    while (std::getline(code, line))
        if (line.find("= MultiResolutionStftLoss(sample_rate=") == std::string::npos) kept += line + "\n";
    return kept;
}

// The first line where two texts differ, from each.
std::string FirstDifference(const std::string& a, const std::string& b) {
    std::istringstream left(a), right(b);
    std::string l, r;
    while (true) {
        const bool more_left = static_cast<bool>(std::getline(left, l)), more_right = static_cast<bool>(std::getline(right, r));
        if (!more_left && !more_right) return {};
        if (!more_left) l = "(the end)";
        if (!more_right) r = "(the end)";
        if (l != r) return ": '" + l + "' became '" + r + "'";
    }
}

// `graph` over `set` (loaded as `dataset`): made with the set loaded, saved
// as a package and as a checkpoint, and opened after the set is gone. A model
// whose size `needs` the number of frames is refused instead, and says so.
void OpensWithoutItsData(const std::string& name, const Graph& graph, const std::string& dataset, const Set& set,
                         const fs::path& work, const std::string& needs) {
    std::cout << name << "\n";
    const std::string saved = paired::SavedGraphJson(graph);
    TrainingConfiguration config;
    std::shared_ptr<cyxwiz::IExecutableModel> made;
    std::string code;
    cyxwiz::TrainingStepInput step;
    std::shared_ptr<cyxwiz::IBatcher> batcher;
    std::optional<cyxwiz::TrainingPassBatches> batches;
    const fs::path package = work / "model.cyxmodel", checkpoint = work / "checkpoint";
    const fs::path recorded = work / "recorded.cyxmodel";  // with the shape its training fed the model, as the Engine exports
    fs::remove_all(package);
    fs::remove_all(recorded);
    fs::remove_all(checkpoint);
    {
        const Loaded loaded(dataset, set);
        config = paired::Compile(graph);
        if (config.HasErrors()) throw std::runtime_error("the graph does not compile: " + paired::ErrorsOf(config));
        code = PyTorchOf(graph);
        af::setSeed(7);
        auto built = cyxwiz::BuildExecutableFromConfig(config);
        if (!built.ok()) throw std::runtime_error("the graph does not build: " + built.error_message);
        batcher = BatcherOf(set, config);
        batches.emplace(*batcher, config);
        if (!batches->Next(step)) throw std::runtime_error("the set gives no batch");
        // A layer sized by what reaches it is made at the first batch.
        (void)ScoresOf(*built.model, config, step);
        const auto exported = cyxwiz::ModelExporter{}.ExportCyxModel(*built.model, nullptr, nullptr, saved, package.string(),
                                                                     cyxwiz::ExportOptions{});
        if (!exported.success) throw std::runtime_error("the package is not saved: " + exported.error_message);
        const auto as_exported = cyxwiz::ModelExporter{}.ExportCyxModel(*built.model, nullptr, nullptr, saved,
                                                                        recorded.string(), cyxwiz::TrainingExportMetadata(config));
        if (!as_exported.success) throw std::runtime_error("the package is not saved: " + as_exported.error_message);
        cyxwiz::TrainingCheckpointState state;
        state.identity.run_id = "made";
        state.identity.graph_json = saved;
        std::string error;
        if (!cyxwiz::SaveTrainingCheckpoint(checkpoint, cyxwiz::CheckpointKind::Best, *built.model, *built.optimizer, state,
                                            error))
            throw std::runtime_error("the checkpoint is not saved: " + error);
        made = std::shared_ptr<cyxwiz::IExecutableModel>(std::move(built.model));
    }
    const Weights weights = runs::WeightsOf(*made);
    const Scores scores = ScoresOf(*made, config, step);
    const auto same = [&](cyxwiz::IExecutableModel& model, const TrainingConfiguration& as) {
        const bool same_weights = runs::WeightsOf(model) == weights;
        return std::pair{same_weights, ScoresOf(model, as, step) == scores};
    };

    std::shared_ptr<cyxwiz::IExecutableModel> imported;
    const auto result = cyxwiz::ModelImporter{}.ImportExecutableModel(package.string(), imported, cyxwiz::ImportOptions{});
    const std::string without = PyTorchOf(graph);
    Check(without == code, "the PyTorch export writes the same" + FirstDifference(code, without));
    if (!config.HasFields()) {  // the shape says how many frames, for a Flatten too
        std::shared_ptr<cyxwiz::IExecutableModel> opened;
        const auto with = cyxwiz::ModelImporter{}.ImportExecutableModel(recorded.string(), opened, cyxwiz::ImportOptions{});
        Check(with.success && opened && runs::WeightsOf(*opened) == weights && ScoresOf(*opened, config, step) == scores,
              "with the shape recorded the package opens, with every weight and the same scores " + with.error_message);
        TrainingConfiguration alone;
        std::string problem;
        const std::vector<int64_t> shape(config.input_shape.begin(), config.input_shape.end());
        Check(cyxwiz::CompileModelGraph(saved, alone, problem, shape) && cyxwiz::KnowsInputShape(alone) &&
                  alone.input_shape == config.input_shape,
              "and says what the model takes " + problem);
    }
    if (!needs.empty()) {
        Check(!result.success && result.error_message.find(needs) != std::string::npos,
              "the package is refused: " + result.error_message);
        const Loaded again(dataset, set);
        const auto with = cyxwiz::ModelImporter{}.ImportExecutableModel(package.string(), imported, cyxwiz::ImportOptions{});
        const bool opened = with.success && imported;
        Check(opened && runs::WeightsOf(*imported) == weights && ScoresOf(*imported, config, step) == scores,
              "with its data set loaded the package opens, with every weight and the same scores " + with.error_message);
        return;
    }
    if (!result.success || !imported) {
        Check(false, "the package opens: " + result.error_message);
    } else {
        const auto [same_weights, same_scores] = same(*imported, config);
        Check(same_weights && same_scores, "the package gives back every weight and the same scores");
    }
    if (!config.RunsOnGraphRuntime()) {  // as Model Serving reads it
        cyxwiz::SequentialModel stack;
        const auto read = cyxwiz::ModelImporter{}.ImportCyxModel(package.string(), stack, cyxwiz::ImportOptions{});
        Weights read_weights;
        for (const auto& [key, tensor] : stack.GetParameters()) read_weights[key] = runs::Floats(tensor);
        Check(read.success && read_weights == weights, "the package opens as a layer stack " + read.error_message);
    }

    TrainingConfiguration stored;
    std::string error;
    const auto opened = cyxwiz::OpenChosenCheckpoint(checkpoint, error);
    if (!opened || !cyxwiz::CompileStoredGraph(opened->Identity().graph_json, stored, error)) {
        Check(false, "the checkpoint's graph compiles: " + error);
        return;
    }
    auto rebuilt = cyxwiz::BuildExecutableFromConfig(stored);
    if (!rebuilt.ok() || !opened->LoadModel(*rebuilt.model, error)) {
        Check(false, "the checkpoint opens: " + rebuilt.error_message + error);
        return;
    }
    const auto [same_weights, same_scores] = same(*rebuilt.model, stored);
    Check(same_weights && same_scores, "the checkpoint gives back every weight and the same scores");
}

using clips::Layers;
using clips::Params;

const Params kLastStep = {{"hidden_size", "8"}, {"return_sequences", "false"}};
const Params kEveryStep = {{"hidden_size", "8"}, {"return_sequences", "true"}};
const Params kSame = {{"filters", "8"}, {"kernel_size", "3"}, {"padding", "same"}};
const Params kFit = {{"filters", "8"}, {"kernel_size", "3"}, {"stride", "2"}, {"padding", "valid"}};

// The Mel and a Conv1D of it meet in an Add, whose steps a GRU reads.
Graph ResidualGraph(const std::string& dataset) {
    clips::Graph g = clips::AudioGraph(dataset, {{T::Conv1D, {{"filters", "12"}, {"kernel_size", "3"}, {"padding", "same"}}},
                                                 {T::Add, {}}, {T::GRU, kLastStep}, {T::Dense, clips::kScores}});
    const auto id = [&g](const std::string& name) {
        return std::find_if(g.nodes.begin(), g.nodes.end(), [&](const gui::MLNode& n) { return n.name == name; })->id;
    };
    g.Link(id("Scaling"), id("Layer 2"), 0, 1);
    return Same(g);
}

// Matching pairs whose text's steps are ended by `type`, not by a GRU, and a Flatten.
Graph PairsWithTextEndedBy(T type, const Params& params) {
    paired::MatchingPairs m = runs::PairsGraph("softmax", 1, 8);
    const int end = m.g.Add(type, "Text end", params), row = m.g.Add(T::Flatten, "One row");
    std::erase_if(m.g.links, [&](const gui::NodeLink& link) { return link.to_node == m.text_gru || link.from_node == m.text_gru; });
    std::erase_if(m.g.nodes, [&](const gui::MLNode& node) { return node.id == m.text_gru; });
    m.g.Link(m.embedding, end);
    m.g.Link(end, row);
    m.g.Link(row, m.text_row);
    return m.g;
}

// Matching pairs whose text goes through a Conv1D that leaves fewer steps.
Graph PairsWithTextConv() {
    paired::MatchingPairs m = runs::PairsGraph("softmax", 1, 8);
    const int conv = m.g.Add(T::Conv1D, "Text conv", kFit);
    std::erase_if(m.g.links, [&](const gui::NodeLink& link) { return link.to_node == m.text_gru; });
    m.g.Link(m.embedding, conv);
    m.g.Link(conv, m.text_gru);
    return m.g;
}

}  // namespace

int main() {
    if (!cyxwiz::test::BeginTrainingOracleTest("test_sound_model_without_data")) return 1;
    const auto start = std::chrono::steady_clock::now();
    const fs::path root = fs::temp_directory_path() /
                          ("cyxwiz_sound_model_without_data_" + std::to_string(start.time_since_epoch().count()));
    fs::create_directories(root);
    cyxwiz::SetProjectCacheRoot(root / "project");
    (void)cyxwiz::loaders::All();  // the loaders install the compiler's dataset hooks
    const auto opens = [&](const std::string& name, const Graph& graph, const std::string& dataset, const Set& set,
                           const std::string& needs = {}) {
        try {
            OpensWithoutItsData(name, graph, dataset, set, root, needs);
        } catch (const std::exception& e) {
            Check(false, std::string("threw: ") + e.what());
        }
    };
    try {
        const Set tones = {clips::WriteClips(root / "tones"), {}};
        const auto classifier = [&](const std::string& name, const Layers& layers, const Params& feature = {},
                                    T type = T::MelSpectrogram, const std::string& statistics = "per_clip") {
            opens(name, Same(clips::AudioGraph("tones", layers, feature, type, statistics)), "tones", tones);
        };
        const auto pooled = [](T type, const Params& params) {
            return Layers{{type, params}, {T::GlobalAvgPool, {}}, {T::Dense, clips::kScores}};
        };
        const Layers gru = {{T::GRU, kLastStep}, {T::Dense, clips::kScores}};
        const auto then_gru = [&gru](Layers layers) {
            layers.insert(layers.end(), gru.begin(), gru.end());
            return layers;
        };
        classifier("GRU on the Mel", gru);
        classifier("LSTM on the Mel, no Normalize", {{T::LSTM, kLastStep}, {T::Dense, clips::kScores}}, {}, T::MelSpectrogram, "");
        classifier("RNN on the Mel, per bin", {{T::RNN, kLastStep}, {T::Dense, clips::kScores}}, {}, T::MelSpectrogram, "per_bin");
        classifier("GRU on MFCC with deltas", gru, {{"deltas", "delta_delta"}, {"n_mfcc", "10"}}, T::MFCC);
        classifier("GRU on a Spectrogram", gru, {}, T::Spectrogram);
        classifier("two GRUs", then_gru({{T::GRU, kEveryStep}, {T::Dropout, {}}}));
        classifier("Conv1D first, then GRU", then_gru({{T::Conv1D, kSame}, {T::ReLU, {}}}));
        classifier("Conv1D stride 2 -> pool -> GRU", then_gru({{T::Conv1D, kFit}, {T::MaxPool1D, {{"pool_size", "2"}, {"stride", "2"}}}}));
        classifier("Conv1D -> Batch Norm -> Global Avg Pool",
                   {{T::Conv1D, kSame}, {T::BatchNorm, {}}, {T::ReLU, {}}, {T::GlobalAvgPool, {}}, {T::Dense, clips::kScores}});
        classifier("Conv1D -> Squeeze-Excitation -> Attentive Pool",
                   {{T::Conv1D, kSame}, {T::SqueezeExcitation, {}}, {T::AttentivePool, {}}, {T::Dense, clips::kScores}});
        classifier("Global Avg Pool on the Mel", {{T::GlobalAvgPool, {}}, {T::Dense, clips::kScores}});
        classifier("Time Distributed -> GRU", then_gru({{T::TimeDistributed, {{"units", "5"}}}}));
        classifier("Layer Norm -> GRU", then_gru({{T::LayerNorm, {}}}));
        classifier("Transformer Encoder -> pool", pooled(T::TransformerEncoder,
                                                         {{"d_model", "12"}, {"num_heads", "2"}, {"dim_feedforward", "16"},
                                                          {"dropout", "0"}, {"ffn_dropout", "0"}}));
        classifier("Multi-Head Attention -> pool", pooled(T::MultiHeadAttention, {{"embed_dim", "12"}, {"num_heads", "2"}}));
        classifier("Reshape -> Conv2D, the frames typed",
                   {{T::Reshape, {{"shape", "16,12,1"}}}, {T::Conv2D, {{"filters", "4"}, {"kernel_size", "3"}, {"padding", "same"}}},
                    {T::Flatten, {}}, {T::Dense, clips::kScores}});
        opens("Reshape -> Conv2D, the frames left to the data",
              Same(clips::AudioGraph("tones", {{T::Reshape, {{"shape", "-1,12,1"}}},
                                               {T::Conv2D, {{"filters", "4"}, {"kernel_size", "3"}, {"padding", "same"}}},
                                               {T::Flatten, {}}, {T::Dense, clips::kScores}})),
              "tones", tones, "known only with the data set 'tones' loaded");
        opens("an Add of the Mel and its Conv1D", ResidualGraph("tones"), "tones", tones);
        opens("Flatten -> Dense", Same(clips::AudioGraph("tones", {{T::Flatten, {}}, {T::Dense, clips::kScores}})), "tones", tones,
              "'Layer 1' needs the full length of a sample, which is known only with the data set 'tones' loaded");
        const auto waveform = [&](const std::string& name, const Layers& layers) {
            opens(name, Same(clips::WaveformGraph("tones", layers)), "tones", tones);
        };
        const Params wide = {{"filters", "8"}, {"kernel_size", "32"}, {"stride", "16"}, {"padding", "valid"}};
        waveform("GRU on the waveform", gru);
        waveform("Conv1D on the waveform, then GRU", then_gru({{T::Conv1D, wide}}));
        waveform("Conv1D on the waveform -> Batch Norm -> Global Avg Pool",
                 {{T::Conv1D, wide}, {T::BatchNorm, {}}, {T::ReLU, {}}, {T::GlobalAvgPool, {}}, {T::Dense, clips::kScores}});

        // Its classes are typed: counted ones need the recordings, whatever the widths.
        const Set voices = {speaker::WriteVoices(root / "voices", 12, 6), {}};
        speaker::Settings typed;
        typed.cosine = {{cyxwiz::kCosineClassesParameter, cyxwiz::kCosineClassesTyped},
                        {cyxwiz::kCosineClassCountParameter, "6"}};
        opens("a speaker model", Same(speaker::SpeakerGraph("voices", typed).g), "voices", voices);

        opens("noise removal", noise::NoiseRemovalGraph({}, {}, "tones").g, "tones", tones);
        noise::NoiseRemoval samples = noise::WaveformGraph();
        samples.g.Node(samples.data).parameters["dataset_name"] = "tones";
        opens("noise removal on the samples", samples.g, "tones", tones);

        const Set pairs = {{}, runs::WritePairs(root / "pairs")};
        opens("matching pairs, softmax", runs::PairsGraph("softmax", 1, 8).g, "speech", pairs);
        opens("matching pairs, sigmoid", runs::PairsGraph("sigmoid", 1, 8).g, "speech", pairs);
        opens("matching pairs, a Conv1D on the text", PairsWithTextConv(), "speech", pairs);
        opens("matching pairs, the mean of the text's steps",
              PairsWithTextEndedBy(T::TensorMean, {{"dim", "0"}, {"keepdim", "true"}}), "speech", pairs);
        opens("matching pairs, the text's first step", PairsWithTextEndedBy(T::TensorIndexSelect, {{"dim", "0"}, {"indices", "0"}}),
              "speech", pairs);
        opens("text and sound joined", paired::AcceptanceGraph("speaker", {}, "64").g, "speech", pairs);
        opens("speech frames by an aligner", paired::AlignerGraph().g, "speech", pairs);
        opens("a voice", paired::VoiceGraph().g, "speech", pairs);
    } catch (const std::exception& e) {
        Check(false, std::string("threw: ") + e.what());
    }
    cyxwiz::SetProjectCacheRoot({});
    std::error_code ignored;
    fs::remove_all(root, ignored);
    const auto ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start).count();
    std::printf("test_sound_model_without_data: %lld ms\n", static_cast<long long>(ms));
    std::cout << (failures ? "FAILED: " + std::to_string(failures) + " checks\n" : std::string("all checks passed\n"));
    return failures ? 1 : 0;
}
