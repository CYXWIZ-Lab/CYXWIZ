// Several losses in one graph at Compile (TOFIX251 251.15 commit 1): a graph
// may carry several (prediction, target, loss) triples; it trains on the sum
// of each loss times its weight. Compile lists every loss in node id order
// (TrainingConfiguration::losses, with its label, weight, target part,
// prediction width) and gives the plan a head per loss; the training path is
// every loss's ancestors that the Data Input reaches. A graph with one loss
// compiles as before, its one entry mirroring loss_type / loss_params /
// loss_node_id.
//
// The optimizers' Loss pin takes a link from each loss (the canvas reads
// max_connections from the node metadata, so dragging, pasting, undo and
// loading take it too); every built-in loss has a Weight, first in its
// settings.
//
// Refused, each by its words: two losses on one prediction; a loss whose
// prediction is made from its own target (ruling Q12, per loss: a part may
// feed the model and another loss's targets); an extension loss or a
// metric-learning loss beside another; a loss that does not reach the
// optimizer; a loss linked to the optimizer that the Data Input does not
// reach; a second optimizer; a target made by a node of the model; gradient
// accumulation (ruling Q7, naming the losses and the setting); token batches;
// losses on the labels read two ways or at two widths; a weight that is not a number above 0; a last op a loss
// applies itself, which a model with several heads cannot leave out; a
// padded target into a loss that reads every position, on the second loss;
// a second Data Input behind the second loss.
//
// No dataset files: the table graphs compile with unloaded data, the paired
// speech graphs read a manifest of 16 rows made here through the dataset
// catalog. Links only cyxwiz-training-core, as the Server Node does.

#include "paired_speech_graph_test_util.h"

#include "../src/core/audio_manifest.h"
#include "../src/core/extension_node_contract.h"
#include "../src/core/extension_node_registry.h"
#include "../src/core/graph_compiler.h"
#include "../src/core/graph_compiler_dataset_hooks.h"
#include "../src/core/graph_node_factory.h"
#include "../src/core/loss_node_types.h"
#include "../src/core/node_metadata_registry.h"

#include <cyxwiz/losses/loss_base.h>

#include <algorithm>
#include <iostream>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace {

using cyxwiz::test::paired_graph::Compile;
using cyxwiz::test::paired_graph::DurationsGraph;
using cyxwiz::test::paired_graph::ErrorsOf;
using cyxwiz::test::paired_graph::Graph;
using cyxwiz::test::paired_graph::PairedBase;
using cyxwiz::test::paired_graph::Params;
using cyxwiz::test::paired_graph::T;

int failures = 0;

void Check(bool condition, const std::string& message) {
    std::cout << "  " << (condition ? "ok  " : "FAIL") << " " << message << "\n";
    if (!condition) ++failures;
}

bool Has(const std::string& text, const std::string& part) { return text.find(part) != std::string::npos; }

const std::string kDot = " \xC2\xB7 ";

// The node an Error with these words is on ("" when there is none).
std::string ErrorNode(const cyxwiz::TrainingConfiguration& config, const std::string& words) {
    for (const auto& issue : config.issues)
        if (issue.level == cyxwiz::IssueLevel::Error && Has(issue.message, words)) return issue.node_name;
    return {};
}

size_t CountErrors(const cyxwiz::TrainingConfiguration& config, const std::string& words) {
    return static_cast<size_t>(std::count_if(config.issues.begin(), config.issues.end(), [&](const auto& issue) {
        return issue.level == cyxwiz::IssueLevel::Error && Has(issue.message, words);
    }));
}

// --- table graphs, made by hand (unloaded data) ---

gui::NodePin Pin(int id, gui::PinType type, const std::string& name, bool is_input) {
    gui::NodePin pin;
    pin.id = id;
    pin.type = type;
    pin.name = name;
    pin.is_input = is_input;
    return pin;
}

gui::MLNode Node(int id, gui::NodeType type, const std::string& name, std::vector<gui::NodePin> inputs,
                 std::vector<gui::NodePin> outputs, const Params& params = {}) {
    gui::MLNode node;
    node.id = id;
    node.type = type;
    node.name = name;
    node.inputs = std::move(inputs);
    node.outputs = std::move(outputs);
    node.parameters = params;
    return node;
}

gui::MLNode DenseNode(int id, const std::string& name, const std::string& units) {
    return Node(id, T::Dense, name, {Pin(id * 100 + 1, gui::PinType::Tensor, "Input", true)},
                {Pin(id * 100 + 2, gui::PinType::Tensor, "Output", false)}, {{"units", units}});
}

gui::MLNode LossNode(int id, T type, const std::string& name, const Params& params = {}) {
    return Node(id, type, name,
                {Pin(id * 100 + 1, gui::PinType::Tensor, "Predictions", true),
                 Pin(id * 100 + 2, gui::PinType::Labels, "Targets", true)},
                {Pin(id * 100 + 3, gui::PinType::Loss, "Loss", false)}, params);
}

gui::MLNode AdamNode(int id, const std::string& name = "Adam") {
    return Node(id, T::Adam, name, {Pin(id * 100 + 1, gui::PinType::Loss, "Loss", true)}, {});
}

struct Table {
    std::vector<gui::MLNode> nodes;
    std::vector<gui::NodeLink> links;
    int next_link = 1;
    void Link(int from_node, int from_pin, int to_node, int to_pin) {
        links.push_back({next_link++, from_node, from_pin, to_node, to_pin});
    }
    gui::MLNode& Node(int id) {
        return *std::find_if(nodes.begin(), nodes.end(), [id](const gui::MLNode& n) { return n.id == id; });
    }
    void Erase(int id) {
        nodes.erase(std::remove_if(nodes.begin(), nodes.end(), [id](const gui::MLNode& n) { return n.id == id; }),
                    nodes.end());
    }
};

// Data (1: Data 101, Labels 102) -> Trunk (2, 8 units) -> Head A (3) ->
// Loss A (10) and Trunk -> Head B (4) -> Loss B (11), both on the labels,
// both into Adam (20). Loss B comes first in the node list: the losses run
// in node id order, not in the list's.
Table TwoHeads(T loss_b = T::CrossEntropyLoss, const std::string& units_b = "3", const Params& params_b = {}) {
    Table t;
    t.nodes.push_back(Node(1, T::DataInput, "Data", {},
                           {Pin(101, gui::PinType::Tensor, "Data", false), Pin(102, gui::PinType::Labels, "Labels", false)},
                           {{"dataset_name", "multi_loss_table"}}));
    t.nodes.push_back(DenseNode(2, "Trunk", "8"));
    t.nodes.push_back(DenseNode(3, "Head A", "3"));
    t.nodes.push_back(DenseNode(4, "Head B", units_b));
    t.nodes.push_back(LossNode(11, loss_b, "Loss B", params_b));
    t.nodes.push_back(LossNode(10, T::CrossEntropyLoss, "Loss A"));
    t.nodes.push_back(AdamNode(20));
    t.Link(1, 101, 2, 201);
    t.Link(2, 202, 3, 301);
    t.Link(2, 202, 4, 401);
    t.Link(3, 302, 10, 1001);
    t.Link(4, 402, 11, 1101);
    t.Link(1, 102, 10, 1002);
    t.Link(1, 102, 11, 1102);
    t.Link(10, 1003, 20, 2001);
    t.Link(11, 1103, 20, 2001);
    return t;
}

cyxwiz::TrainingConfiguration CompileTable(const Table& t) {
    return cyxwiz::GraphCompiler{}.Compile(t.nodes, t.links, true);
}

// The part `part` to the loss's Targets pin in place of what fed it, through
// the util's Field (the one place that knows which node gives the parts).
void TargetFromPart(Graph& g, int loss, const std::string& part) {
    const int targets = g.Node(loss).inputs.at(1).id;
    g.links.erase(std::remove_if(g.links.begin(), g.links.end(),
                                 [&](const gui::NodeLink& l) { return l.to_node == loss && l.to_pin == targets; }),
                  g.links.end());
    g.Field(part, loss, 1);
}

bool PlanHas(const cyxwiz::TrainingConfiguration& config, int node_id) {
    const auto& nodes = config.graph_plan.nodes;
    return std::any_of(nodes.begin(), nodes.end(), [node_id](const auto& n) { return n.node_id == node_id; });
}

// --- paired speech graphs (a manifest of 16 rows) ---

const char* const kTexts[16] = {"the cat sat", "a dog ran", "we sing",    "hello there", "red sky",   "blue sea",
                                "old tree",    "my hat",    "the dog sat", "a cat ran",  "we ran",    "hello sky",
                                "red sea",     "blue tree", "old hat",     "my cat"};

void Install() {
    auto manifest = std::make_shared<cyxwiz::AudioManifest>();
    manifest->paired = true;
    manifest->fingerprint = "multi loss";
    manifest->columns = {"file", "text", "speaker", "durations"};
    for (size_t i = 0; i < 16; ++i) {
        cyxwiz::AudioManifestRow row;
        row.path = "clip" + std::to_string(i) + ".wav";
        row.sample_rate = 8000;
        row.channels = 1;
        row.frames = 1500 + 30 * static_cast<int64_t>(i);
        row.rms = 0.1;
        row.text = kTexts[i];
        row.speaker = std::string(1, static_cast<char>('A' + i % 3));
        row.line = i + 2;
        manifest->rows.push_back(row);
    }
    cyxwiz::GraphCompilerDatasetHooks hooks;
    hooks.is_dataset_registered = [](const std::string&) { return true; };
    hooks.labels_from_structure = [](const std::string& category) -> std::optional<bool> {
        return category == "audio" || category == "paired_speech";
    };
    hooks.preprocessing_domain = [](const std::string& category) -> std::optional<cyxwiz::PreprocessingDomain> {
        if (category == "audio" || category == "paired_speech") return cyxwiz::PreprocessingDomain::Audio;
        return std::nullopt;
    };
    cyxwiz::SetGraphCompilerDatasetHooks(hooks);
    cyxwiz::GraphDatasetCatalog catalog;
    catalog.is_kind = [](const std::string&, cyxwiz::GraphDatasetKind kind) {
        return kind == cyxwiz::GraphDatasetKind::Audio;
    };
    catalog.audio_clips = [manifest](const std::string&) -> std::optional<cyxwiz::GraphAudioClips> {
        return cyxwiz::GraphAudioClips{8000, 1950, cyxwiz::AudioClipMode::Whole, 1500, manifest};
    };
    cyxwiz::SetGraphDatasetCatalog(catalog);
}

struct Speech {
    Graph g;
    int embedding = -1, text_pool = -1, scores = -1, speaker_loss = -1, adam = -1;
};

// The durations model (DurationsGraph: text -> Embedding -> Head -> 'Loss',
// MSE on log(1 + durations), weight 0.1; the audio pin to an unread Mel)
// with a speaker head on the same Embedding: -> Global Avg Pool -> Dense 3
// -> 'Speaker loss' (Cross Entropy on the speaker), into the same Adam.
Speech SpeechTwoHeads(const Params& loader_params = {}) {
    Graph base = PairedBase({{"audio_durations", "column"}}, "speech", {}, loader_params, T::MSELoss);
    base.Node(base.loss).parameters[cyxwiz::kLossTargetsParameter] = cyxwiz::kLossTargetsLog1p;
    base.Node(base.loss).parameters[cyxwiz::kLossWeightParameter] = "0.1";
    Speech s{DurationsGraph({{T::MelSpectrogram, "Mel"}}, std::move(base))};
    Graph& g = s.g;
    for (const auto& node : g.nodes) {
        if (node.type == T::Embedding) s.embedding = node.id;
        if (node.type == T::Adam) s.adam = node.id;
    }
    s.text_pool = g.Add(T::GlobalAvgPool, "Text pool");
    s.scores = g.Add(T::Dense, "Speaker scores", {{"units", "3"}});
    s.speaker_loss = g.Add(T::CrossEntropyLoss, "Speaker loss");
    g.Link(s.embedding, s.text_pool);
    g.Link(s.text_pool, s.scores);
    g.Link(s.scores, s.speaker_loss, 0, 0);
    g.Field("speaker", s.speaker_loss, 1);
    g.Link(s.speaker_loss, s.adam);
    return s;
}

// (1) Two heads on a table's labels compile: the losses in node id order,
// their weights, widths and labels; a plan head each; both heads on the path.
void CheckTableTwoHeads() {
    std::cout << "two heads on a table's labels\n";
    const auto config = CompileTable(TwoHeads(T::CrossEntropyLoss, "3", {{cyxwiz::kLossWeightParameter, "0.5"}}));
    Check(!config.HasErrors(), "compiles (old: one dataset-reachable loss only): " + ErrorsOf(config));
    Check(config.losses.size() == 2 && config.losses[0].node_id == 10 && config.losses[1].node_id == 11,
          "both losses, in node id order (Loss B is first in the node list)");
    if (config.losses.size() != 2) return;
    Check(config.losses[0].label == "Loss A" && config.losses[1].label == "Loss B",
          "labels are the node names (no named part): " + config.losses[0].label + ", " + config.losses[1].label);
    Check(config.losses[0].weight == 1.0f && config.losses[1].weight == 0.5f, "weights 1 and 0.5");
    Check(config.losses[0].output_size == 3 && config.losses[1].output_size == 3, "each prediction gives 3 values");
    Check(!config.losses[0].continuous && !config.losses[1].continuous && config.losses[0].target_part.empty(),
          "both read the labels as classes");
    Check(config.loss_node_id == 10 && config.loss_type == T::CrossEntropyLoss,
          "the single-loss fields are the first loss's");
    const auto& heads = config.graph_plan.heads;
    Check(heads.size() == 2 && heads[0] == cyxwiz::CompiledLossHead{10, 1001, 1002, 1003} &&
              heads[1] == cyxwiz::CompiledLossHead{11, 1101, 1102, 1103},
          "a plan head per loss, with its pins");
    Check(PlanHas(config, 3) && PlanHas(config, 4), "the training path holds both heads (every loss's ancestors)");
    Check(config.RunsOnGraphRuntime(), "several losses run on the graph runtime");
    Check(config.losses[0].prediction_pin_id == 1001 && config.losses[1].prediction_pin_id == 1101,
          "each loss's Predictions pin");
}

// (2) A one-loss graph: one entry, mirroring the single-loss fields.
void CheckOneLoss() {
    std::cout << "a graph with one loss\n";
    Table t = TwoHeads();
    t.Erase(4);
    t.Erase(11);
    t.links.erase(std::remove_if(t.links.begin(), t.links.end(),
                                 [](const gui::NodeLink& l) { return l.to_node == 4 || l.to_node == 11 || l.from_node == 11; }),
                  t.links.end());
    const auto config = CompileTable(t);
    Check(!config.HasErrors(), "compiles: " + ErrorsOf(config));
    Check(config.losses.size() == 1 && config.losses[0].node_id == config.loss_node_id &&
              config.losses[0].type == config.loss_type && config.losses[0].params == config.loss_params &&
              config.losses[0].weight == 1.0f && config.losses[0].output_size == config.output_size,
          "one entry, the single-loss fields' loss, weight 1");
    Check(config.graph_plan.heads.size() == 1 && config.graph_plan.heads[0].loss_node_id == 10, "one plan head");
    Check(!config.RunsOnGraphRuntime(), "a one-loss chain stays a layer stack");
    Check(!PlanHas(config, 4), "a path without the removed head");
}

// (3) The weight: a finite number above 0, on any loss; a single loss at
// another weight compiles (it trains weight x loss).
void CheckWeight() {
    std::cout << "the weight\n";
    for (const std::string bad : {"0", "-1", "abc", "nan", "inf", "1x"}) {
        Table t = TwoHeads(T::CrossEntropyLoss, "3", {{cyxwiz::kLossWeightParameter, bad}});
        const auto config = CompileTable(t);
        Check(ErrorNode(config, "Weight must be a number above 0 (it multiplies this loss in the total)") == "Loss B",
              "weight '" + bad + "' refused on its node: " + ErrorsOf(config));
    }
    Table one = TwoHeads();
    one.Node(10).parameters[cyxwiz::kLossWeightParameter] = "0.25";
    const auto config = CompileTable(one);
    Check(!config.HasErrors() && config.losses.at(0).weight == 0.25f, "weight 0.25 read: " + ErrorsOf(config));
    one.Node(10).parameters[cyxwiz::kLossWeightParameter] = "";
    Check(CompileTable(one).losses.at(0).weight == 1.0f, "an empty weight is 1");
    // The run's loss by name (a run's record, a saved model): a single loss
    // names its weight when it is not 1, as each of several does.
    cyxwiz::TrainingConfiguration single;
    single.loss_type = T::MSELoss;
    Check(cyxwiz::RunLossName(single) == single.GetLossName(), "one loss of weight 1: its name alone");
    single.loss_params[cyxwiz::kLossWeightParameter] = "0.5";
    Check(cyxwiz::RunLossName(single) == "0.5 x " + single.GetLossName(),
          "one loss of weight 0.5: the weight before its name, got " + cyxwiz::RunLossName(single));
}

// (4) The metadata: the optimizers' Loss pin takes several links; every
// built-in loss has a Weight, first, default 1.
void CheckMetadata() {
    std::cout << "the node metadata\n";
    int next_node = 1, next_pin = 1;
    for (const T type : {T::SGD, T::Adam, T::AdamW, T::RMSprop, T::Adagrad, T::NAdam, T::Adadelta, T::LAMB,
                         T::Lion, T::Adamax, T::RAdam, T::Adafactor, T::Muon, T::ASGD, T::Rprop, T::LARS}) {
        const auto optimizer = gui::CreateGraphNode(type, "Optimizer", next_node, next_pin);
        const auto pin = std::find_if(optimizer.inputs.begin(), optimizer.inputs.end(),
                                      [](const gui::NodePin& p) { return p.type == gui::PinType::Loss; });
        Check(pin != optimizer.inputs.end() && pin->max_connections == gui::PIN_UNLIMITED,
              "optimizer type " + std::to_string(static_cast<int>(type)) + ": its Loss pin takes several links");

        auto table = TwoHeads();
        table.Node(20).type = type;
        table.Node(20).name = "Optimizer";
        table.Node(20).parameters = optimizer.parameters;
        const auto config = CompileTable(table);
        Check(!config.HasErrors() && config.optimizer_type == type && config.optimizer_node_id == 20 &&
                  config.losses.size() == 2 && config.graph_plan.heads.size() == 2,
              "optimizer type " + std::to_string(static_cast<int>(type)) +
                  ": both loss heads reach the selected optimizer. " + ErrorsOf(config));
    }
    auto& registry = cyxwiz::NodeMetadataRegistry::Instance();
    registry.Initialize();
    for (const T type : {T::MSELoss, T::CrossEntropyLoss, T::FocalLoss, T::BCELoss, T::BCEWithLogits, T::L1Loss,
                         T::SmoothL1Loss, T::HuberLoss, T::NLLLoss, T::SoftDiceLoss, T::TverskyLoss, T::JaccardLoss,
                         T::TripletLoss, T::ContrastiveLoss, T::CosineEmbeddingLoss}) {
        const auto* metadata = registry.GetMetadata(type);
        Check(metadata && !metadata->parameters.empty() &&
                  metadata->parameters.front().name == cyxwiz::kLossWeightParameter &&
                  metadata->parameters.front().default_value == "1" &&
                  metadata->parameters.front().display_name == "Weight",
              "loss type " + std::to_string(static_cast<int>(type)) + ": Weight first, default 1");
    }
    const auto mse = gui::CreateGraphNode(T::MSELoss, "MSE Loss", next_node, next_pin);
    Check(mse.parameters.count(cyxwiz::kLossWeightParameter) && mse.parameters.at(cyxwiz::kLossWeightParameter) == "1",
          "a new loss node carries weight 1");
}

// (5) Two losses on one prediction pin.
void CheckSharedPrediction() {
    std::cout << "two losses on one prediction\n";
    Table t = TwoHeads();
    for (auto& link : t.links)
        if (link.to_node == 11 && link.to_pin == 1101) {
            link.from_node = 3;
            link.from_pin = 302;
        }
    const auto config = CompileTable(t);
    Check(ErrorNode(config, "'Loss A' and 'Loss B' read the same prediction ('Head A' Output): give each loss its own "
                            "prediction pin") == "Loss B",
          "refused: " + ErrorsOf(config));
}

// (6) An extension loss beside another.
class NoLossFactory final : public cyxwiz::ITensorLossFactory {
public:
    std::unique_ptr<cyxwiz::Loss> CreateLoss(const std::map<std::string, std::string>&,
                                             std::string& error) const override {
        error = "not built in this test";
        return nullptr;
    }
};

void CheckExtensionLoss() {
    std::cout << "an extension loss beside another\n";
    std::string error;
    auto registration = cyxwiz::ExtensionNodeRegistry::Registration{};
    registration.descriptor.provider_id = "test.multi";
    registration.descriptor.type_name = "Custom";
    registration.descriptor.kind = cyxwiz::ExtensionNodeKind::Loss;
    registration.descriptor.loss_target = cyxwiz::ExtensionLossTarget::Categorical;
    registration.descriptor.metadata.name = "Custom";
    cyxwiz::SetExtensionLossPorts(registration.descriptor.metadata);
    registration.descriptor.source_path = "test://test.multi";
    registration.loss_factory = std::make_shared<NoLossFactory>();
    Check(cyxwiz::ExtensionNodeRegistry::Instance().Register(std::move(registration), error),
          "the extension loss registers: " + error);
    Table t = TwoHeads();
    int next_node = 30, next_pin = 3000;
    gui::MLNode custom = gui::CreateExtensionGraphNode("test.multi:Custom", next_node, next_pin);
    custom.name = "Custom";
    for (auto& link : t.links) {
        if (link.to_node == 11) {
            link.to_pin = custom.inputs.at(link.to_pin == 1101 ? 0 : 1).id;
            link.to_node = custom.id;
        }
        if (link.from_node == 11) {
            link.from_node = custom.id;
            link.from_pin = custom.outputs.at(0).id;
        }
    }
    t.Erase(11);
    t.nodes.push_back(std::move(custom));
    const auto config = CompileTable(t);
    Check(ErrorNode(config, "'Custom' is an extension loss, which has no weight: a graph with several losses takes "
                            "built-in losses") == "Custom",
          "refused: " + ErrorsOf(config));
    cyxwiz::ExtensionNodeRegistry::Instance().RemoveByProvider("test.multi");
}

// (7) A metric-learning loss beside another.
void CheckMetricLearningLoss() {
    std::cout << "a metric-learning loss beside another\n";
    const auto config = CompileTable(TwoHeads(T::TripletLoss));
    Check(ErrorNode(config, "'Loss B' trains on stacked pairs or triplets: it trains alone") == "Loss B",
          "refused: " + ErrorsOf(config));
    const auto preference = CompileTable(TwoHeads(T::PreferencePairLoss));
    Check(ErrorNode(preference, "'Loss B' trains on pairs of a chosen and a rejected answer: it trains alone") ==
              "Loss B",
          "a Preference Loss beside another is refused: " + ErrorsOf(preference));
}

// (8) A loss that does not reach the optimizer, and one the Data Input does
// not reach.
void CheckOptimizerAndDataInput() {
    std::cout << "every loss into the optimizer, every loss from the Data Input\n";
    Table t = TwoHeads();
    t.nodes.push_back(AdamNode(21, "Second Adam"));
    for (auto& link : t.links)
        if (link.from_node == 11) {
            link.to_node = 21;
            link.to_pin = 2101;
        }
    const auto config = CompileTable(t);
    Check(ErrorNode(config, "'Loss B' does not reach the optimizer 'Adam': link its Loss output to the optimizer's "
                            "Loss pin, which takes every loss") == "Loss B",
          "a loss into another optimizer refused: " + ErrorsOf(config));

    Table apart = TwoHeads();
    apart.nodes.push_back(Node(40, T::DataInput, "Other data", {},
                               {Pin(4001, gui::PinType::Tensor, "Data", false),
                                Pin(4002, gui::PinType::Labels, "Labels", false)},
                               {{"dataset_name", "multi_loss_other"}}));
    for (auto& link : apart.links) {
        if (link.to_node == 4 && link.to_pin == 401) {
            link.from_node = 40;
            link.from_pin = 4001;
        }
        if (link.to_node == 11 && link.to_pin == 1102) {
            link.from_node = 40;
            link.from_pin = 4002;
        }
    }
    const auto unreached = CompileTable(apart);
    Check(Has(ErrorsOf(unreached), "is linked to the optimizer 'Adam', and 'Data' does not reach it: every loss of a "
                                   "graph trains on its one Data Input") ||
              Has(ErrorsOf(unreached), "is linked to the optimizer 'Adam', and 'Other data' does not reach it"),
          "a loss the Data Input does not reach is refused, not left out: " + ErrorsOf(unreached));
}

// (8b) A run steps one optimizer: a second one on a training loss is refused;
// one with nothing linked to it misses its Loss input, and is not named twice.
void CheckOneOptimizer() {
    std::cout << "one optimizer a run\n";
    const std::string words = "'Second Adam' is a second optimizer on this graph's losses, and a run steps one "
                              "('Adam'): remove 'Second Adam', and link every loss to 'Adam'";
    Table both = TwoHeads();
    both.nodes.push_back(AdamNode(21, "Second Adam"));
    const auto spare = CompileTable(both);
    Check(ErrorNode(spare, "Required input pin 'Loss'") == "Second Adam" &&
              CountErrors(spare, "is a second optimizer on this graph's losses") == 0,
          "a second optimizer with nothing linked to it misses its Loss: " + ErrorsOf(spare));
    for (const auto& link : std::vector<gui::NodeLink>(both.links))
        if (link.from_node == 11) both.Link(11, link.from_pin, 21, 2101);
    const auto one_loss = CompileTable(both);
    Check(ErrorNode(one_loss, words) == "Second Adam", "a second optimizer on one loss is refused: " + ErrorsOf(one_loss));
    for (const auto& link : std::vector<gui::NodeLink>(both.links))
        if (link.to_node == 20 && link.from_node != 11) both.Link(link.from_node, link.from_pin, 21, 2101);
    const auto every_loss = CompileTable(both);
    Check(CountErrors(every_loss, "is a second optimizer on this graph's losses") == 1,
          "two optimizers, each on both losses, refused once: " + ErrorsOf(every_loss));
}

// (9) Gradient accumulation with several losses (ruling Q7): the losses and
// the setting named.
void CheckGradientAccumulation() {
    std::cout << "gradient accumulation with several losses\n";
    Install();
    const auto config = Compile(SpeechTwoHeads({{"grad_accum_steps", "2"}}).g);
    Check(ErrorNode(config, "Gradient accumulation sums batches by one loss's count, and this graph trains 2 losses "
                            "('Loss', 'Speaker loss'): set the Data Loader's grad_accum_steps to 1") == "Loader",
          "refused on the Data Loader: " + ErrorsOf(config));
    const auto one = Compile(SpeechTwoHeads({{"grad_accum_steps", "1"}}).g);
    Check(!Has(ErrorsOf(one), "Gradient accumulation"), "a window of 1 compiles");
}

// (10) Token batches with several losses.
void CheckTokenBatches() {
    std::cout << "token batches with several losses\n";
    Table t = TwoHeads();
    t.Node(1).parameters["file_category"] = "sequence_text";
    t.Node(1).parameters["token_column"] = "tokens";
    t.Node(1).parameters["tag_column"] = "ner_tags";
    const auto config = CompileTable(t);
    Check(config.sequence_batch.enabled, "a token batch");
    Check(ErrorNode(config, "Token tagging and language models train one loss, and this graph has 2 ('Loss A', "
                            "'Loss B')") == "Loss B",
          "refused: " + ErrorsOf(config));
}

// (11) The labels read one way, at one width.
void CheckLabelsOneWay() {
    std::cout << "losses on the labels read them one way\n";
    const auto kinds = CompileTable(TwoHeads(T::MSELoss));
    Check(ErrorNode(kinds, "'Loss B' and 'Loss A' both read the labels, which a run reads one way: give them the "
                           "same kind of loss (regression losses, or the same class loss)") == "Loss B",
          "classes and numbers refused: " + ErrorsOf(kinds));
    const auto widths = CompileTable(TwoHeads(T::CrossEntropyLoss, "4"));
    Check(ErrorNode(widths, "The prediction of 'Loss B' gives 4 values a row, and that of 'Loss A' gives 3 for the "
                            "same labels: give both the labels' width") == "Loss B",
          "two widths refused: " + ErrorsOf(widths));
    Table regression = TwoHeads(T::L1Loss, "3");
    regression.Node(10).type = T::MSELoss;
    const auto both = CompileTable(regression);
    Check(!Has(ErrorsOf(both), "which a run reads one way"), "two regression losses on the labels: one way");
}

// (12) A last op a loss applies itself, on a model with several heads.
void CheckLeftOutActivation() {
    std::cout << "a Softmax before Cross Entropy, with several losses\n";
    Table t = TwoHeads();
    t.nodes.push_back(Node(5, T::Softmax, "Softmax B", {Pin(501, gui::PinType::Tensor, "Input", true)},
                           {Pin(502, gui::PinType::Tensor, "Output", false)}));
    for (auto& link : t.links)
        if (link.to_node == 11 && link.to_pin == 1101) {
            link.to_node = 5;
            link.to_pin = 501;
        }
    t.Link(5, 502, 11, 1101);
    const auto config = CompileTable(t);
    Check(ErrorNode(config, "'Loss B' applies 'Softmax B' itself, and a graph with several losses leaves no layer out "
                            "of its model: remove 'Softmax B'") == "Softmax B",
          "refused on the Softmax: " + ErrorsOf(config));
    Check(config.output_activation_left_out_node_id == -1, "nothing left out");
}

// (13) A second Data Input behind the second loss: today's words, for that loss.
void CheckSecondDataInput() {
    std::cout << "a second Data Input behind the second loss\n";
    Table t = TwoHeads();
    t.nodes.push_back(Node(40, T::DataInput, "Other data", {},
                           {Pin(4001, gui::PinType::Tensor, "Data", false)}, {{"dataset_name", "multi_loss_other"}}));
    t.nodes.push_back(DenseNode(41, "Other", "8"));
    t.nodes.push_back(Node(42, T::Concatenate, "Join",
                           {Pin(4201, gui::PinType::Tensor, "Input 1", true),
                            Pin(4202, gui::PinType::Tensor, "Input 2", true)},
                           {Pin(4203, gui::PinType::Tensor, "Output", false)}, {{"dim", "1"}}));
    for (auto& link : t.links)
        if (link.to_node == 4 && link.to_pin == 401) {
            link.to_node = 42;
            link.to_pin = 4201;
        }
    t.Link(40, 4001, 41, 4101);
    t.Link(41, 4102, 42, 4202);
    t.Link(42, 4203, 4, 401);
    const auto config = CompileTable(t);
    Check(Has(ErrorsOf(config), "This model reads from 2 Data Inputs") &&
              Has(ErrorsOf(config), "into loss 'Loss B'"),
          "refused for 'Loss B': " + ErrorsOf(config));
}

// (14) Two heads on a paired speech set: the durations (MSE on log(1 +
// durations), weight 0.1) and the speaker (Cross Entropy).
void CheckSpeechTwoHeads() {
    std::cout << "two heads on a paired speech set\n";
    Install();
    Speech s = SpeechTwoHeads();
    const auto config = Compile(s.g);
    Check(!config.HasErrors(), "compiles: " + ErrorsOf(config));
    if (config.losses.size() != 2) {
        Check(false, "two losses");
        return;
    }
    const auto& durations = config.losses[0];
    const auto& speaker = config.losses[1];
    Check(durations.label == "Loss" + kDot + "durations" && speaker.label == "Speaker loss" + kDot + "speaker",
          "labels name the part: " + durations.label + ", " + speaker.label);
    Check(durations.target_part == "durations" && durations.target_padded && durations.continuous &&
              durations.weight == 0.1f && durations.output_size == 1,
          "the durations loss: padded numbers, weight 0.1, one value a token");
    Check(speaker.target_part == "speaker" && !speaker.target_padded && !speaker.continuous &&
              speaker.weight == 1.0f && speaker.output_size == 3,
          "the speaker loss: classes, weight 1, 3 values");
    const auto* field = config.FieldNamed("speaker");
    Check(field && field->role == cyxwiz::FieldRole::Target, "the speaker is a target");
    Check(PlanHas(config, s.scores) && PlanHas(config, s.text_pool), "the speaker head is on the path");

    // Same names read alike: the node numbers tell them apart.
    Speech same = SpeechTwoHeads();
    same.g.Node(same.speaker_loss).name = "Loss";
    TargetFromPart(same.g, same.speaker_loss, "durations");
    same.g.Node(same.speaker_loss).type = T::MSELoss;
    same.g.Node(same.scores).parameters["units"] = "1";
    const auto alike = Compile(same.g);
    if (alike.losses.size() == 2) {
        Check(alike.losses[0].label == "Loss" + kDot + "durations (#" + std::to_string(alike.losses[0].node_id) + ")" &&
                  alike.losses[1].label ==
                      "Loss" + kDot + "durations (#" + std::to_string(alike.losses[1].node_id) + ")",
              "two labels alike get their node numbers: " + alike.losses[0].label + ", " + alike.losses[1].label);
    } else {
        Check(false, "two losses alike");
    }
}

// (15) The copy rule, per loss (ruling Q12): a loss whose prediction is made
// from its own target is refused; a part that feeds the model and another
// loss's targets is not.
void CheckCopyRule() {
    std::cout << "a loss whose prediction is made from its own target\n";
    Install();
    // The speaker into the speaker head and its loss's targets.
    Speech copy = SpeechTwoHeads();
    const int speaker_embedding =
        copy.g.Add(T::Embedding, "Speaker embedding", {{"num_embeddings", "8"}, {"embedding_dim", "4"}});
    const int join = copy.g.Add(T::Concatenate, "Join speaker", {{"dim", "1"}});
    copy.g.Field("speaker", speaker_embedding);
    copy.g.links.erase(std::remove_if(copy.g.links.begin(), copy.g.links.end(),
                                      [&](const gui::NodeLink& l) {
                                          return l.from_node == copy.text_pool && l.to_node == copy.scores;
                                      }),
                       copy.g.links.end());
    copy.g.Link(copy.text_pool, join, 0, 0);
    copy.g.Link(speaker_embedding, join, 0, 1);
    copy.g.Link(join, copy.scores);
    const auto copied = Compile(copy.g);
    Check(ErrorNode(copied, "'Speaker loss" + kDot + "speaker' reads the speaker as its target, and its prediction is "
                            "made from the speaker: a model that reads its own target learns to copy it") ==
              "Speaker loss",
          "refused on the loss: " + ErrorsOf(copied));
    Check(CountErrors(copied, "learns to copy it") == 1, "once, for that loss only");

    // The durations into the speaker head and the durations loss's targets:
    // the durations loss's prediction is made from the text only.
    Speech feeds = SpeechTwoHeads();
    const int durations_embedding =
        feeds.g.Add(T::Embedding, "Durations embedding", {{"num_embeddings", "64"}, {"embedding_dim", "4"}});
    const int durations_pool = feeds.g.Add(T::GlobalAvgPool, "Durations pool");
    const int join_durations = feeds.g.Add(T::Concatenate, "Join durations", {{"dim", "1"}});
    feeds.g.Field("durations", durations_embedding);
    feeds.g.Link(durations_embedding, durations_pool);
    feeds.g.links.erase(std::remove_if(feeds.g.links.begin(), feeds.g.links.end(),
                                       [&](const gui::NodeLink& l) {
                                           return l.from_node == feeds.text_pool && l.to_node == feeds.scores;
                                       }),
                        feeds.g.links.end());
    feeds.g.Link(feeds.text_pool, join_durations, 0, 0);
    feeds.g.Link(durations_pool, join_durations, 0, 1);
    feeds.g.Link(join_durations, feeds.scores);
    const auto fed = Compile(feeds.g);
    Check(!Has(ErrorsOf(fed), "learns to copy it") && !Has(ErrorsOf(fed), "feeds both the model"),
          "a part into the model and another loss's targets passes: " + ErrorsOf(fed));
    const auto* field = fed.FieldNamed("durations");
    Check(field && field->role == cyxwiz::FieldRole::Input && !fed.losses.empty() &&
              fed.losses[0].target_part == "durations",
          "the durations are an input of the model and the durations loss's target");
}

// (16) A padded target into a loss that reads every position, on the second loss.
void CheckPaddedTargetSecondLoss() {
    std::cout << "a padded target into Cross Entropy, as the second loss\n";
    Install();
    Speech s = SpeechTwoHeads();
    TargetFromPart(s.g, s.speaker_loss, "durations");
    const auto config = Compile(s.g);
    Check(ErrorNode(config, "'Speaker loss' reads every position of its targets, and the durations target is padded "
                            "after each row's text") == "Speaker loss",
          "refused on that loss: " + ErrorsOf(config));
}

// (15b) A target made by a node of the model, a second encoder's output, is
// no target a run can give: refused by both names, through a step or not.
void CheckTargetFromTheModel() {
    std::cout << "a loss whose target is a second encoder\n";
    Install();
    Graph g = cyxwiz::test::paired_graph::DurationsGraph({{T::MelSpectrogram, "Mel"}});
    Check(!Compile(g).HasErrors(), "the durations as the target compile: " + ErrorsOf(Compile(g)));
    const int loss = g.loss;
    const int targets = g.Node(loss).inputs[1].id;
    g.links.erase(std::remove_if(g.links.begin(), g.links.end(),
                                 [targets](const gui::NodeLink& link) { return link.to_pin == targets; }),
                  g.links.end());
    const int embedding = g.Add(T::Embedding, "Second encoder", {{"num_embeddings", "64"}, {"embedding_dim", "8"}});
    const int head = g.Add(T::TimeDistributed, "Second head", {{"units", "1"}});
    g.Field("text", embedding);
    g.Link(embedding, head);
    g.Link(head, loss, 0, 1);
    const auto config = Compile(g);
    Check(ErrorNode(config, "'Loss' takes its Targets from 'Second head', a node of the model, which a run cannot give "
                            "it as a target. Wire them from the Data Loader's pins") == "Loss",
          "refused: " + ErrorsOf(config));
}

}  // namespace

int main() {
    std::cout << "test_graph_compiler_multi_loss\n";
    CheckTableTwoHeads();
    CheckOneLoss();
    CheckWeight();
    CheckMetadata();
    CheckSharedPrediction();
    CheckExtensionLoss();
    CheckMetricLearningLoss();
    CheckOptimizerAndDataInput();
    CheckOneOptimizer();
    CheckGradientAccumulation();
    CheckTokenBatches();
    CheckLabelsOneWay();
    CheckLeftOutActivation();
    CheckSecondDataInput();
    CheckSpeechTwoHeads();
    CheckCopyRule();
    CheckTargetFromTheModel();
    CheckPaddedTargetSecondLoss();
    std::cout << (failures == 0 ? "PASS" : "FAIL (" + std::to_string(failures) + ")") << "\n";
    return failures == 0 ? 0 : 1;
}
