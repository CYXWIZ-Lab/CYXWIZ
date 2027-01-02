// The Properties "AS COMPILED" card (TOFIX123) on real graphs: the NER
// example (word + POS fusion) and the Berean full-data decoder, compiled and
// built exactly as the Engine does, with no dataset loaded.
#include "../src/core/data_parts.h"
#include "../src/core/compiled_node_presentation.h"
#include "../src/core/graph_compiler.h"
#include "../src/core/graph_document.h"
#include "../src/core/model_builder.h"
#include "../src/core/rl_graph_compile.h"
#include "rl_graph_test_support.h"
#include "../src/gui/loaders/data_loader.h"

#include <nlohmann/json.hpp>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

// Graph-only: no file loaders, so datasets are not read.
namespace cyxwiz::loaders {
DataLoader* GetByCategory(FileCategory) { return nullptr; }
DataLoader* GetByRegisteredDataset(const std::string&) { return nullptr; }
FileCategory FileCategoryFromString(const std::string&) { return FileCategory::Tabular; }
}  // namespace cyxwiz::loaders

namespace {

void Check(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        std::exit(1);
    }
}

std::filesystem::path RepoRoot() {
    auto dir = std::filesystem::current_path();
    while (!dir.empty()) {
        if (std::filesystem::exists(dir / "examples" / "cyxgraph" / "NER")) return dir;
        const auto parent = dir.parent_path();
        if (parent == dir) break;
        dir = parent;
    }
    return std::filesystem::current_path();
}

struct Compiled {
    cyxwiz::GraphDocument graph;
    cyxwiz::TrainingConfiguration config;
    std::map<size_t, long long> layer_parameters;
    bool parameters_counted = false;
};

Compiled CompileAndCount(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    Check(in.is_open(), "could not open " + path.string());
    std::stringstream text;
    text << in.rdbuf();
    Compiled out;
    std::string error;
    Check(cyxwiz::ParseGraphDocument(text.str(), out.graph, error), "graph should load: " + error);
    out.config = cyxwiz::GraphCompiler{}.Compile(out.graph.nodes, out.graph.links, true);
    auto built = cyxwiz::BuildExecutableFromConfig(out.config);
    if (built.ok()) {
        std::vector<std::pair<std::string, long long>> named;
        for (const auto& [name, tensor] : built.model->GetParameters()) {
            named.emplace_back(name, static_cast<long long>(tensor.NumElements()));
        }
        out.layer_parameters =
            cyxwiz::CountParametersPerLayer(named, cyxwiz::CompiledLayerOfModule(built.module_provenance));
        out.parameters_counted = true;
    }
    return out;
}

int IdNamed(const cyxwiz::GraphDocument& graph, const std::string& name) {
    for (const auto& node : graph.nodes) {
        if (node.name == name) return node.id;
    }
    Check(false, "missing node " + name);
    return -1;
}

cyxwiz::CompiledNodeCard Card(const Compiled& compiled, const std::string& name, const std::string& type_label,
                              bool data_loaded = true) {
    cyxwiz::CompiledNodeInputs inputs;
    inputs.state = cyxwiz::LiveCompileState::Compiled;
    inputs.config = &compiled.config;
    inputs.data_loaded = data_loaded;
    inputs.layer_parameters = compiled.layer_parameters;
    inputs.parameters_counted = compiled.parameters_counted;
    inputs.type_label = type_label;
    return cyxwiz::BuildCompiledNodeCard(compiled.graph.nodes, compiled.graph.links,
                                         IdNamed(compiled.graph, name), inputs);
}

void CheckFormatting() {
    Check(cyxwiz::FormatCompiledCount(3002048) == "3,002,048" && cyxwiz::FormatCompiledCount(0) == "0" &&
              cyxwiz::FormatCompiledCount(256) == "256",
          "counts are grouped by thousands");
    Check(cyxwiz::FormatCompiledCount((std::numeric_limits<long long>::min)()) == "-9,223,372,036,854,775,808",
          "the signed minimum formats without negating it");
    Check(cyxwiz::FormatCompiledBytes(1425408) == "1.36 MB" && cyxwiz::FormatCompiledBytes(791808) == "773.2 KB" &&
              cyxwiz::FormatCompiledBytes(0) == "0 bytes",
          "memory uses 1024-based units");
    Check(cyxwiz::FormatCompiledShape({96, 116}) == "[96, 116]", "shapes print as [a, b]");
    const auto per_layer = cyxwiz::CountParametersPerLayer(
        {{"layer0.weight", 10}, {"layer2.layer0.forward.W_ih", 3}, {"layer2.layer1.forward.W_ih", 4}, {"other", 9}},
        {{0, 0}, {1, 1}, {2, 2}});
    Check(per_layer.at(0) == 10 && per_layer.at(2) == 7 && per_layer.size() == 2,
          "parameter names are summed per top-level layer index");
    const long long limit = (std::numeric_limits<long long>::max)();
    Check(cyxwiz::CountParametersPerLayer({{"layer0.weight", limit - 1}, {"layer0.bias", 1}}, {{0, 0}}).at(0) == limit,
          "the largest signed layer total fits");
    bool refused = false;
    try {
        cyxwiz::CountParametersPerLayer({{"layer0.weight", limit}, {"layer0.bias", 1}}, {{0, 0}});
    } catch (const std::overflow_error&) {
        refused = true;
    }
    Check(refused, "an unrepresentable layer sum stops the live count");
    // Layer 0 made a layout module and its own, layer 1 the third.
    const auto shifted = cyxwiz::CountParametersPerLayer({{"layer1.weight", 10}, {"layer2.gamma", 3}},
                                                         {{0, 0}, {1, 0}, {2, 1}});
    Check(shifted.at(0) == 10 && shifted.at(1) == 3 && shifted.size() == 2,
          "a module's parameters go to the layer that made it, not to the layer with its number");
    const auto norm = cyxwiz::CountParametersPerLayer(
        {{"layer1.gamma", 16}, {"layer1.beta", 16}, {"layer1.running_mean", 16}, {"layer1.running_var", 16}},
        {{0, 0}, {1, 1}});
    Check(norm.at(1) == 32, "BatchNorm's running statistics are not learnable parameters (PyTorch buffers)");
}

// Before its data is loaded a layer may have no shape: "-", not "[]" and "[16]".
void CheckUnknownShape() {
    gui::MLNode pool;
    pool.id = 1;
    pool.type = gui::NodeType::GlobalAvgPool;
    cyxwiz::CompiledLayer layer;
    layer.node_id = 1;
    layer.type = pool.type;
    cyxwiz::TrainingConfiguration config;
    config.is_valid = true;
    config.batch_size = 16;
    config.layers = {layer};
    cyxwiz::CompiledNodeInputs inputs;
    inputs.state = cyxwiz::LiveCompileState::Compiled;
    inputs.config = &config;
    inputs.type_label = "Global Avg Pool";
    const auto card = cyxwiz::BuildCompiledNodeCard({pool}, {}, 1, inputs);
    Check(card.input_sample == "-" && card.input_batch == "-" && card.output_sample == "-" &&
              card.output_batch == "-" && card.output_memory == "-",
          "a layer with no shape yet shows none: " + card.input_sample + " " + card.output_batch + " " +
              card.output_memory);
}

// A loss on a pin of the Data Loader (TOFIX251 251.14): what it
// averages over and what it compares with; a table run's loss shows neither.
void CheckPaddedTargetLossCard() {
    gui::MLNode loader;
    loader.id = 1;
    loader.name = "Loader";
    loader.type = gui::NodeType::DataLoader;
    gui::MLNode loss;
    loss.id = 4;
    loss.name = "Durations loss";
    loss.type = gui::NodeType::MSELoss;
    loss.parameters = {{"reduction", "mean"}, {"targets", "log1p"}};
    cyxwiz::TrainingConfiguration config;
    config.is_valid = true;
    config.field_node_id = 1;
    config.loss_node_id = 4;
    cyxwiz::CompiledFieldPin durations;
    durations.name = "durations";
    durations.type = cyxwiz::kNumberListType;
    durations.role = cyxwiz::FieldRole::Target;
    durations.lengths_padded = true;
    config.fields = {durations};
    cyxwiz::CompiledNodeInputs inputs;
    inputs.state = cyxwiz::LiveCompileState::Compiled;
    inputs.config = &config;
    inputs.type_label = "MSE Loss";
    const auto detail = [](const cyxwiz::CompiledNodeCard& card, const std::string& key) {
        for (const auto& [name, value] : card.details)
            if (name == key) return value;
        return std::string("(none)");
    };
    const auto card = cyxwiz::BuildCompiledNodeCard({loader, loss}, {}, 4, inputs);
    Check(detail(card, "Reduction") == "mean over the real steps of each row",
          "the durations loss averages over real steps: " + detail(card, "Reduction"));
    Check(detail(card, "Target") == "'durations' of 'Loader', as log(1 + target)",
          "it compares with log(1 + durations): " + detail(card, "Target"));

    config.fields.front().name = "audio";
    config.fields.front().type = cyxwiz::kSoundType;
    loss.parameters = {{"reduction", "sum"}};
    const auto audio = cyxwiz::BuildCompiledNodeCard({loader, loss}, {}, 4, inputs);
    Check(detail(audio, "Reduction") == "sum over the real steps of each row" &&
              detail(audio, "Target") == "'audio' of 'Loader'",
          "the audio loss sums over real steps: " + detail(audio, "Reduction") + ", " + detail(audio, "Target"));

    config.fields.front().name = "speaker";
    config.fields.front().type = cyxwiz::kCategoryType;
    config.fields.front().lengths_padded = false;
    loss.type = gui::NodeType::CrossEntropyLoss;
    loss.parameters = {};
    const auto speaker = cyxwiz::BuildCompiledNodeCard({loader, loss}, {}, 4, inputs);
    Check(detail(speaker, "Reduction") == "mean over every row", "the speaker loss averages over every row: " +
                                                                    detail(speaker, "Reduction"));

    // A target made inside the model: the aligner's Durations, over the
    // text's lengths (Align mode: no durations part).
    {
        gui::MLNode aligner;
        aligner.id = 7;
        aligner.name = "Aligner";
        aligner.type = gui::NodeType::MonotonicAlignment;
        gui::MLNode duration_loss = loss;
        duration_loss.type = gui::NodeType::MSELoss;
        duration_loss.parameters = {{"reduction", "mean"}, {"targets", "log1p"}};
        cyxwiz::TrainingConfiguration made = config;
        cyxwiz::CompiledFieldPin text;
        text.name = "text";
        text.type = cyxwiz::kTextType;
        text.role = cyxwiz::FieldRole::Input;
        text.lengths_padded = true;
        made.fields = {text};
        cyxwiz::CompiledLoss compiled;
        compiled.node_id = 4;
        compiled.target_made_by = {7, 70, "durations"};
        made.losses = {compiled};
        cyxwiz::CompiledNodeInputs made_inputs = inputs;
        made_inputs.config = &made;
        const auto made_card = cyxwiz::BuildCompiledNodeCard({loader, duration_loss, aligner}, {}, 4, made_inputs);
        Check(detail(made_card, "Reduction") == "mean over real tokens (the text lengths)",
              "a made target's loss averages over real tokens: " + detail(made_card, "Reduction"));
        Check(detail(made_card, "Target") == "Durations of 'Aligner', found while training, as log(1 + target)",
              "it compares with the aligner's Durations: " + detail(made_card, "Target"));

        // The recordings' pitch per character, a Duration Average's.
        gui::MLNode average = aligner;
        average.name = "Average";
        average.type = gui::NodeType::DurationAverage;
        gui::MLNode pitch_loss = duration_loss;
        pitch_loss.parameters = {{"reduction", "mean"}};
        made.losses.front().target_made_by.part = "pitch";
        const auto pitch_card = cyxwiz::BuildCompiledNodeCard({loader, pitch_loss, average}, {}, 4, made_inputs);
        Check(detail(pitch_card, "Target").rfind("Pitch per character of 'Average'", 0) == 0,
              "the pitch loss compares with the average: " + detail(pitch_card, "Target"));
    }

    {
        gui::MLNode sound;
        sound.id = 8;
        sound.name = "Sound";
        sound.type = gui::NodeType::MelToAudio;
        const auto sound_card = cyxwiz::BuildCompiledNodeCard({loader, loss, sound}, {}, 8, inputs);
        Check(sound_card.role == "Speak only", "a Mel to Audio node says where it runs: " + sound_card.role);
    }

    config.fields.clear();
    const auto table = cyxwiz::BuildCompiledNodeCard({loader, loss}, {}, 4, inputs);
    Check(table.details.empty(), "a table run's loss card has no Reduction or Target row");

    // Several losses (TOFIX251 251.15): each card names its weight and the
    // head whose output it reads.
    gui::MLNode head;
    head.id = 3;
    head.name = "Duration head";
    head.type = gui::NodeType::Dense;
    cyxwiz::CompiledLayer head_layer;
    head_layer.node_id = 3;
    head_layer.output_shape = {7, 1};
    config.layers = {head_layer};
    cyxwiz::CompiledLoss first;
    first.node_id = 4;
    first.weight = 0.1f;
    first.prediction_pin_id = 41;
    cyxwiz::CompiledLoss second;
    second.node_id = 5;
    config.losses = {first, second};
    gui::NodeLink into_loss{};
    into_loss.from_node = 3;
    into_loss.to_node = 4;
    into_loss.to_pin = 41;
    const auto several = cyxwiz::BuildCompiledNodeCard({loader, head, loss}, {into_loss}, 4, inputs);
    Check(detail(several, "Weight") == "0.1 (the total is each loss times its weight)",
          "with several losses the card names the weight: " + detail(several, "Weight"));
    Check(detail(several, "Prediction") == "'Duration head', [7, 1] a sample",
          "and the head it reads: " + detail(several, "Prediction"));
    // One loss at another weight: the weight row only.
    config.losses = {first};
    const auto weighted = cyxwiz::BuildCompiledNodeCard({loader, head, loss}, {into_loss}, 4, inputs);
    Check(detail(weighted, "Weight") == "0.1 (the run trains and reports weight x loss)" &&
              detail(weighted, "Prediction") == "(none)",
          "one loss at weight 0.1: " + detail(weighted, "Weight"));
}

// A paired speech feature node the model does not read (TOFIX251 251.14):
// its card says it gives the frames, not that it is off the training path.
void CheckUnreadFeatureNodeCard() {
    gui::MLNode mel;
    mel.id = 7;
    mel.name = "Mel";
    mel.type = gui::NodeType::MelSpectrogram;
    gui::MLNode other = mel;
    other.id = 8;
    other.name = "Other";
    cyxwiz::TrainingConfiguration config;
    config.is_valid = true;
    config.audio_preprocessing.has_feature_node = true;
    config.audio_preprocessing.feature_node_id = 7;
    cyxwiz::CompiledNodeInputs inputs;
    inputs.state = cyxwiz::LiveCompileState::Compiled;
    inputs.config = &config;
    const auto card = cyxwiz::BuildCompiledNodeCard({mel, other}, {}, 7, inputs);
    Check(card.role == "Gives each recording's frames, which durations are counted in; the model does not read them",
          "the unread feature node's card says what it gives: " + card.role);
    const auto off = cyxwiz::BuildCompiledNodeCard({mel, other}, {}, 8, inputs);
    Check(off.role == "Not on the training path", "another node off the path keeps its words: " + off.role);
}

void CheckNer() {
    const auto ner = CompileAndCount(RepoRoot() / "examples" / "cyxgraph" / "NER" / "ner_bilstm_sequence_tagger.cyxgraph");
    Check(ner.config.is_valid, "NER compiles offline");

    const auto concat = Card(ner, "Concat Word + POS", "Concatenate");
    Check(concat.kind == cyxwiz::CompiledStatusKind::Ok && concat.status == "Compiled", "NER concat compiled");
    const auto unloaded = Card(ner, "Concat Word + POS", "Concatenate", false);
    Check(unloaded.kind == cyxwiz::CompiledStatusKind::Pending && unloaded.status == "Compiled, data not loaded" &&
              unloaded.status_note == "Data not loaded: shapes come from the saved data contract.",
          "with the data not loaded the chip says so, as Compile reports it");
    Check(concat.role == "Layer 1 of 4: word + POS fusion (with Word Embedding and POS Embedding)",
          "fused layer role names both Embeddings: " + concat.role);
    Check(concat.input_sample == "[96, 2]" && concat.output_sample == "[96, 116]" &&
              concat.input_batch == "[32, 96, 2]" && concat.output_batch == "[32, 96, 116]",
          "fused layer shapes per sample and batch");
    Check(concat.output_memory == "1.36 MB", "fused layer output memory per batch");
    Check(concat.parameters == "3,002,048" && concat.parameter_memory == "11.45 MB",
          "fused layer parameters from the built model");
    Check(concat.parameter_note.find("Word 30,000 x 100 (3,000,000) + POS 128 x 16 (2,048)") == 0,
          "fused layer parameter breakdown: " + concat.parameter_note);

    const auto word = Card(ner, "Word Embedding", "Embedding");
    Check(word.role == "Part of layer 1 (word + POS fusion); the layer is built on Concat Word + POS",
          "word Embedding is part of the fused layer: " + word.role);
    Check(word.select_node_id == IdNamed(ner.graph, "Concat Word + POS") &&
              word.select_label == "Select Concat Word + POS",
          "word Embedding offers to select the fused layer's node");
    Check(word.input_sample == "[96]" && word.output_sample == "[96, 100]" && word.parameters == "3,000,000",
          "word Embedding shapes and parameters");
    // Alter metadata only. A valid element count can still exceed the byte range.
    if constexpr (sizeof(size_t) == sizeof(uint64_t)) {
        auto large = ner;
        auto& parameters = large.config.layers.at(0).parameters;
        parameters["word_num_embeddings"] = "4611686018427387904";
        parameters["word_embedding_dim"] = "2";
        const auto boundary = Card(large, "Word Embedding", "Embedding");
        Check(boundary.parameters == "9,223,372,036,854,775,808" && boundary.parameter_memory == "out of range",
              "preserve the exact count and avoid wrapping the byte estimate");
        parameters["word_embedding_dim"] = "4";
        const auto overflow = Card(large, "Word Embedding", "Embedding");
        Check(overflow.parameters == "not counted" && overflow.parameter_memory == "-" &&
                  Card(large, "Concat Word + POS", "Concatenate").parameter_note.find("Word not counted") == 0,
              "both views refuse an overflowing embedding product");
        parameters["word_num_embeddings"] = "12invalid";
        Check(Card(large, "Word Embedding", "Embedding").parameters == "not counted",
              "a partial number cannot become a smaller vocabulary");
    }

    const auto lstm = Card(ner, "BiLSTM Sequence Encoder", "LSTM");
    Check(lstm.role == "Layer 2 of 4: LSTM" && lstm.input_sample == "[96, 116]" && lstm.output_sample == "[96, 256]" &&
              lstm.parameters == "647,168" && lstm.output_memory == "3.00 MB",
          "BiLSTM compiled facts");

    Check(lstm.parameters_label == "Learnable parameters", "a trained layer's weights are learnable parameters");
    {
        // The node's Frozen setting: the weights are counted, not learned.
        Compiled frozen = ner;
        for (auto& layer : frozen.config.layers) {
            if (layer.name == "BiLSTM Sequence Encoder") layer.parameters["frozen"] = "true";
        }
        const auto card = Card(frozen, "BiLSTM Sequence Encoder", "LSTM");
        Check(card.parameters_label == "Weights" && card.parameters == "647,168 frozen" &&
                  card.parameter_note == "Frozen: these weights stay as they are while the rest trains.",
              "a frozen layer's card: " + card.parameters_label + " " + card.parameters);
    }

    const auto dropout = Card(ner, "Dropout", "Dropout");
    Check(dropout.parameters == "0" && dropout.output_sample == "[96, 256]", "Dropout has no parameters");

    const auto data = Card(ner, "NER Sentence CSV", "Data Input", false);
    Check(data.role == "Data source for the model" && data.output_sample == "[96]",
          "the Data Input shows the model input it provides");
    Check(data.status_note == "Data not loaded: shapes come from the saved data contract.",
          "unloaded data is said plainly");

    const auto split = Card(ner, "Split 80/10/10", "Data Split");
    Check(split.role == "On the training path; not a model layer" && !split.has_shapes, "Split is not a layer");

    // dim = 1: the Concatenate has its own error, so it shows no shapes.
    auto broken = ner;
    for (auto& node : broken.graph.nodes) {
        if (node.name == "Concat Word + POS") node.parameters["dim"] = "1";
    }
    broken.config = cyxwiz::GraphCompiler{}.Compile(broken.graph.nodes, broken.graph.links, true);
    const auto failed = Card(broken, "Concat Word + POS", "Concatenate");
    Check(failed.kind == cyxwiz::CompiledStatusKind::Failed && !failed.has_shapes,
          "a node with its own compile error shows no shapes");
    Check(!failed.issues.empty() && failed.issues.front().error &&
              failed.issues.front().message.find("Concatenate dim is 1") != std::string::npos,
          "the node's own compiler error is listed");
    // Since 7f862079 (TOFIX140 A2) the branched-graph shape pass also reports
    // the merge mismatch on the node: [96, 100] and [96, 16] differ outside dim 1.
    Check(failed.issues.size() == 2 && failed.issues[1].error &&
              failed.issues[1].message.find("Concatenate inputs differ outside dim 1") != std::string::npos,
          "the node's shape-mismatch error is listed too");
    Check(failed.status_note == "2 errors on this node. Shapes appear once the graph compiles.",
          "status names the node's error count: " + failed.status_note);
    Check(failed.role == "Word + POS fusion, rejected by the compiler (see below)",
          "a rejected fusion Concatenate says what it would have been: " + failed.role);

    cyxwiz::CompiledNodeInputs counting;
    counting.state = cyxwiz::LiveCompileState::Compiled;
    counting.config = &ner.config;
    counting.parameters_counting = true;
    const auto pending = cyxwiz::BuildCompiledNodeCard(ner.graph.nodes, ner.graph.links,
                                                        IdNamed(ner.graph, "BiLSTM Sequence Encoder"), counting);
    Check(pending.parameters == "counting..." && pending.output_sample == "[96, 256]",
          "shapes show at once while parameters are still counting");

    cyxwiz::CompiledNodeInputs none;
    const auto not_compiled = cyxwiz::BuildCompiledNodeCard(ner.graph.nodes, ner.graph.links,
                                                             IdNamed(ner.graph, "Dropout"), none);
    Check(not_compiled.status == "Not compiled yet" && !not_compiled.has_shapes, "before the first compile");

    // Data Pipeline mode: no training compile, even with an older result around.
    cyxwiz::CompiledNodeInputs pipeline = counting;
    pipeline.state = cyxwiz::LiveCompileState::Failed;
    pipeline.data_pipeline = true;
    const auto pipeline_card = cyxwiz::BuildCompiledNodeCard(ner.graph.nodes, ner.graph.links,
                                                             IdNamed(ner.graph, "Dropout"), pipeline);
    Check(pipeline_card.status == "Not compiled for training" && !pipeline_card.has_shapes &&
              pipeline_card.kind == cyxwiz::CompiledStatusKind::None,
          "a Data Pipeline graph shows no training compile status");
}

void CheckBerean() {
    const auto path = RepoRoot() / "examples" / "thinking_llm" / "Project Berean" / "cyxgraph" /
                      "berean_base_corpus_qknorm_T7recipe_train_v1.cyxgraph";
    if (!std::filesystem::exists(path)) {
        std::cout << "Berean graph not present (untracked example); skipped\n";
        return;
    }
    const auto berean = CompileAndCount(path);
    const auto block = Card(berean, "llama_style + QK-norm block 2", "TransformerDecoder", false);
    Check(block.role == "Layer 3 of 7: TransformerDecoder" && block.input_sample == "[256, 128]" &&
              block.output_batch == "[8, 256, 128]" && block.parameters == "197,952" &&
              block.parameter_memory == "773.2 KB" && block.output_memory == "1.00 MB",
          "Berean decoder block compiled facts");
    if (!berean.config.is_valid) {
        // Offline the generation-preview dataset is missing: errors elsewhere,
        // the block still shows the shapes that compile gave it.
        Check(block.kind == cyxwiz::CompiledStatusKind::Failed && block.has_shapes,
              "errors on other nodes keep this node's compiled shapes");
    }
}

void CheckDataOnlyGraph() {
    // A data recipe (a source and an SQL step, no model) is not a failed compile.
    std::vector<gui::MLNode> nodes(2);
    nodes[0].id = 1;
    nodes[0].type = gui::NodeType::DataInput;
    nodes[0].name = "Books";
    nodes[1].id = 2;
    nodes[1].type = gui::NodeType::SQLQuery;
    nodes[1].name = "Paragraphs";
    nodes[1].parameters = {{"query", "SELECT * FROM input"}, {"input_alias", "input"}, {"sql_contract_version", "1"}};
    const std::vector<gui::NodeLink> links;
    const auto config = cyxwiz::GraphCompiler{}.Compile(nodes, links, true);
    Check(!config.is_valid, "a data-only graph does not compile for training");
    cyxwiz::CompiledNodeInputs inputs;
    inputs.state = cyxwiz::LiveCompileState::Failed;
    inputs.config = &config;
    const auto card = cyxwiz::BuildCompiledNodeCard(nodes, links, 2, inputs);
    Check(card.status == "No model to compile" && card.kind == cyxwiz::CompiledStatusKind::None,
          "a data step in a data-only graph is not shown as a failed compile: " + card.status);
    Check(card.issues.empty() && card.no_shapes_text.find("rejected") == std::string::npos,
          "training-graph complaints are not listed as the data step's errors");

    // A training graph that was refused before its layers were read is a
    // failed compile, not a data recipe.
    nodes.emplace_back();
    nodes.back().id = 3;
    nodes.back().type = gui::NodeType::CrossEntropyLoss;
    nodes.back().name = "Loss";
    cyxwiz::TrainingConfiguration refused;
    refused.is_valid = false;
    inputs.config = &refused;
    const auto failed = cyxwiz::BuildCompiledNodeCard(nodes, links, 2, inputs);
    Check(failed.status == "Compile failed" && failed.kind == cyxwiz::CompiledStatusKind::Failed,
          "a refused graph with a loss is a failed compile: " + failed.status);
}

// The Data Split's card on an image graph (TOFIX178 1.5): the parts by class.
void CheckImageSplitCard() {
    std::vector<gui::MLNode> nodes(2);
    nodes[0].id = 1;
    nodes[0].type = gui::NodeType::DataInput;
    nodes[0].name = "Pets";
    nodes[1].id = 2;
    nodes[1].type = gui::NodeType::DataSplit;
    nodes[1].name = "Data Split";
    cyxwiz::TrainingConfiguration config;
    config.is_valid = true;
    config.data_split_node_id = 2;
    config.stratified = true;
    config.split_seed = 42;
    auto& split = config.image_split;
    split.known = true;
    split.class_names = split.shown_names = {"cat", "dog"};
    split.images = 19997;
    split.unreadable = 3;
    split.parts = {15997, 2000, 2000};
    split.per_class = {{7999, 1000, 1000}, {7998, 1000, 1000}};
    cyxwiz::CompiledNodeInputs inputs;
    inputs.state = cyxwiz::LiveCompileState::Compiled;
    inputs.config = &config;
    const std::vector<gui::NodeLink> links;
    auto card = cyxwiz::BuildCompiledNodeCard(nodes, links, 2, inputs);
    Check(card.role == "Splits the 19,997 images once, by class, the same way every run (seed 42).",
          "the split card says what it does: " + card.role);
    Check(card.table_columns == std::vector<std::string>({"", "cat", "dog", "images"}), "a column per class");
    Check(card.table_rows.size() == 3 &&
              card.table_rows[0] == std::vector<std::string>({"Train", "7,999", "7,998", "15,997"}) &&
              card.table_rows[2] == std::vector<std::string>({"Test", "1,000", "1,000", "2,000"}),
          "a row per part");
    Check(card.show_split_link && card.no_shapes_text.empty(), "the link to Data Studio, no shapes text");
    bool left_out = false;
    for (const auto& note : card.notes) left_out = left_out || note == "Left out before the split: 3 unreadable, 0 by the graph's steps.";
    Check(left_out, "the unreadable images are noted");

    // A wired Test dataset is that part whole; more than six classes show totals.
    config.dataset_roles.test.dataset_name = "holdout";
    config.image_split_test = split;
    config.image_split_test.parts = {0, 0, 500};
    config.image_split_test.per_class = {{0, 0, 250}, {0, 0, 250}};
    card = cyxwiz::BuildCompiledNodeCard(nodes, links, 2, inputs);
    Check(card.table_rows[2] == std::vector<std::string>({"Test", "250", "250", "500"}), "the wired Test part");
    bool wired = false;
    for (const auto& note : card.notes) wired = wired || note == "Test: all of 'holdout', wired to this split.";
    Check(wired, "the wired dataset is named");
    config.dataset_roles.test.dataset_name.clear();
    config.image_split_test = {};
    split.shown_names = {"a", "b", "c", "d", "e", "f", "g"};
    card = cyxwiz::BuildCompiledNodeCard(nodes, links, 2, inputs);
    Check(card.table_columns == std::vector<std::string>({"", "images"}) &&
              card.table_rows[1] == std::vector<std::string>({"Validation", "2,000"}),
          "seven classes: totals only");
}

}  // namespace

// An RL graph (TOFIX195 S4.3): what each node is in the PPO run, no data or shapes
void CheckRlGraph() {
    cyxwiz::SetRLEnvironmentLookup([](const std::string& key, const std::map<std::string, std::string>&,
                                      cyxwiz::plugin::PluginEnvironmentInfo& info, std::string&) {
        if (key != "cyxwiz.builtin:CartPole-v1") return false;
        info.id = "CartPole-v1";
        info.observation = {{"State", 4}};
        info.actions = {{.choices = 2}};
        return true;
    });
    rl_graph_test::Ids id{};
    const auto g = rl_graph_test::Pattern(id);
    cyxwiz::GraphCompiler compiler;
    const auto config = compiler.Compile(g.nodes, g.links, true);
    cyxwiz::CompiledNodeInputs in;
    in.state = cyxwiz::LiveCompileState::Compiled;
    in.config = &config;
    const auto head = cyxwiz::BuildCompiledNodeCard(g.nodes, g.links, id.phead, in);
    Check(head.status == "Compiled" && head.role == "Ends the policy network: 2 logits" &&
              head.status_note.find("PPO on CartPole-v1 x 8") != std::string::npos,
          "the Policy Head's card: " + head.role + " / " + head.status_note);
    const auto layer = cyxwiz::BuildCompiledNodeCard(g.nodes, g.links, id.v2, in);
    Check(layer.role == "Layer 3 of 4 of the value network", "a value layer's card: " + layer.role);

    // One action from one observation value is said in the singular, several in the plural, for each learner
    auto numbers = std::make_shared<cyxwiz::RLTrainingConfiguration>(*config.rl);
    auto with_numbers = config;
    with_numbers.rl = numbers;
    in.config = &with_numbers;
    const auto head_of = [&](cyxwiz::RLAlgorithm algorithm, size_t observation, size_t actions) {
        numbers->algorithm = algorithm;
        numbers->observation_size = observation;
        numbers->policy_outputs = actions;
        numbers->environment.actions.assign(actions, {.low = -1.0f, .high = 1.0f});
        return cyxwiz::BuildCompiledNodeCard(g.nodes, g.links, id.phead, in);
    };
    auto said = head_of(cyxwiz::RLAlgorithm::PPO, 1, 1);
    Check(said.role == "Ends the policy network: 1 action mean" &&
              said.no_shapes_text == "Each network takes the 1 observation value of a copy; the policy gives 1 action "
                                     "mean, the value network 1 value.",
          "PPO with one action: " + said.role + " / " + said.no_shapes_text);
    said = head_of(cyxwiz::RLAlgorithm::PPO, 17, 6);
    Check(said.role == "Ends the policy network: 6 action means" &&
              said.no_shapes_text == "Each network takes the 17 observation values of a copy; the policy gives 6 action "
                                     "means, the value network 1 value.",
          "PPO with six actions: " + said.role + " / " + said.no_shapes_text);
    said = head_of(cyxwiz::RLAlgorithm::SAC, 1, 1);
    Check(said.role == "Ends the policy network: 1 action mean and log standard deviation, tanh-squashed" &&
              said.no_shapes_text == "The policy takes the 1 observation value of a copy and gives 1 action; each Q "
                                     "network takes them with the 1 action value and gives 1 value.",
          "SAC with one action: " + said.role + " / " + said.no_shapes_text);
    said = head_of(cyxwiz::RLAlgorithm::SAC, 17, 6);
    Check(said.role == "Ends the policy network: 6 action means and log standard deviations, tanh-squashed" &&
              said.no_shapes_text == "The policy takes the 17 observation values of a copy and gives 6 actions; each Q "
                                     "network takes them with the 6 action values and gives 1 value.",
          "SAC with six actions: " + said.role + " / " + said.no_shapes_text);
    said = head_of(cyxwiz::RLAlgorithm::TD3, 3, 1);
    Check(said.role == "Ends the policy network: 1 action, deterministic through tanh",
          "TD3 with one action: " + said.role);
    said = head_of(cyxwiz::RLAlgorithm::TD3, 17, 6);
    Check(said.role == "Ends the policy network: 6 actions, deterministic through tanh",
          "TD3 with six actions: " + said.role);
    in.config = &config;
    auto broken = g;
    broken.Unlink(id.pa2, id.phead);
    const auto failed_config = compiler.Compile(broken.nodes, broken.links, true);
    in.config = &failed_config;
    in.state = cyxwiz::LiveCompileState::Failed;
    const auto failed = cyxwiz::BuildCompiledNodeCard(broken.nodes, broken.links, id.phead, in);
    Check(failed.status == "Compile failed" && !failed.issues.empty(),
          "a broken RL graph's card says the compile failed, with the head's issue");
    cyxwiz::SetRLEnvironmentLookup(nullptr);
}

int main() {
    CheckRlGraph();
    CheckFormatting();
    CheckUnknownShape();
    CheckPaddedTargetLossCard();
    CheckUnreadFeatureNodeCard();
    CheckNer();
    CheckBerean();
    CheckDataOnlyGraph();
    CheckImageSplitCard();
    std::cout << "Compiled node presentation passed\n";
    return 0;
}
