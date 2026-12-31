#pragma once

#include "executable_model.h"
#include "graph_compiler.h"
#include <cyxwiz/sequential.h>
#include <cyxwiz/loss.h>
#include <cyxwiz/optimizer.h>
#include <cstddef>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace cyxwiz {

struct LabelPolicy;  // label_policy.h

// Exact origin of a SequentialModel module created from one compiled graph
// layer. A missing module_index means the compiled layer did not create a
// module. The builder owns this mapping so callers do not infer it again.
struct BuiltModuleProvenance {
    size_t compiled_layer_index = 0;
    // The module's index in the whole model, as its parameters' names give it
    // (a stage's model holds modules from SequentialModel::FirstModuleIndex()
    // on; 0 for a whole model).
    std::optional<size_t> module_index;
    int node_id = -1;
    std::string node_name;
    gui::NodeType node_type = gui::NodeType::Dense;
    std::string module_name{};
    std::vector<size_t> input_shape{};
    std::vector<size_t> output_shape{};
    std::map<std::string, std::string> configured_parameters{};

    bool created() const { return module_index.has_value(); }
};

// The compiled layer each module was made for, by module index: the N of a
// parameter's name "layerN.<rest>" counts modules, and one layer can make
// several (a Conv1D section or a recurrent layer on time-series rows puts
// layout modules before its own), so N is not the layer's index.
std::map<size_t, size_t> CompiledLayerOfModule(const std::vector<BuiltModuleProvenance>& provenance);

// Gives a chain that is not told yet where each node's modules end (a model
// loaded from a file, or handed over as a bare SequentialModel) what the
// builder gives its own (SequentialExecutableModel::SetNodeEnds), when `config`
// has a side node on a layer inside the graph (embedding_node_id). A graph
// model knows its nodes.
void GiveNodeEnds(IExecutableModel& model, const TrainingConfiguration& config);

// The modules of the layer stack `config` builds up to the layer its side
// nodes read; nullopt when that is the model's own output, or the graph is no
// layer stack. For a saved model, which is served as its modules alone.
std::optional<size_t> ModulesUpToEmbedding(const TrainingConfiguration& config);

// Result of assembling a SequentialModel + Loss + Optimizer from a
// compiled TrainingConfiguration. On failure, `model` is nullptr and the
// builder has already logged the reason.
struct BuiltModel {
    std::unique_ptr<SequentialModel> model;
    std::unique_ptr<Loss>            loss;
    std::unique_ptr<Optimizer>       optimizer;
    std::string                      error_message;
    std::vector<BuiltModuleProvenance> module_provenance;

    bool ok() const { return model != nullptr; }
};

struct BuiltExecutableModel {
    std::unique_ptr<IExecutableModel> model;
    std::unique_ptr<Loss>             loss;
    std::unique_ptr<Optimizer>        optimizer;
    std::string                       error_message;
    std::vector<BuiltModuleProvenance> module_provenance;

    bool ok() const { return model != nullptr; }
};

// Effective loss settings resolved by the same code path used to construct
// the runtime Loss. Debugging and UI surfaces consume this value instead of
// re-parsing graph strings or copying backend defaults.
struct ResolvedLossConfiguration {
    gui::NodeType loss_type = gui::NodeType::CrossEntropyLoss;
    std::string loss_name;
    Reduction reduction = Reduction::Mean;
    bool ignore_index_applicable = false;
    int ignore_index = -100;
    bool class_weights_applicable = false;
    std::vector<float> class_weights;
    bool label_smoothing_applicable = false;
    float label_smoothing = 0.0f;
    std::optional<float> pos_weight;
    std::optional<float> alpha;
    std::optional<float> beta;
    std::optional<float> gamma;
    std::optional<float> smooth;
    std::optional<float> margin;
};

// Effective optimizer settings resolved by the same path that constructs the
// runtime Optimizer. Optional values are present only when the selected
// backend optimizer consumes them.
struct ResolvedOptimizerConfiguration {
    gui::NodeType optimizer_type = gui::NodeType::Adam;
    std::string optimizer_name;
    float learning_rate = 0.001f;
    std::optional<float> momentum;
    std::optional<float> beta1;
    std::optional<float> beta2;
    std::optional<float> epsilon;
    std::optional<float> rmsprop_alpha;
    std::optional<float> adadelta_rho;
    std::map<std::string, double> dense_options;
    std::optional<float> weight_decay;
    std::optional<bool> nesterov;  // SGD
};

// The compiled layers [first_layer, end_layer) of a layer stack: one stage of
// a model cut into consecutive stages (model_stage.h).
struct ModelStageRange {
    size_t first_layer = 0;
    size_t end_layer = 0;
};

// Build SequentialModel + Loss + Optimizer from a TrainingConfiguration.
// Pure function — no side effects beyond logging. Shared between
// TrainingExecutor (real training) and DebugExecutor (one-step local
// debug sanity check). `labels`: the run's label policy, whose class weights
// the loss takes (BuildLossFromConfig).
// `stage`: only that stage's layers. Each layer before it is still built,
// for its shapes and its random draws in the whole model's order, and
// dropped before the next one (SequentialModel::DropModules), so the stage
// starts as the whole model would on the same seed; the layers after it are
// not built. Parameter names keep the whole model's module index, and the
// provenance lists the stage's layers only, each module_index the whole
// model's (the stage's model holds modules from FirstModuleIndex() on).
BuiltModel BuildSequentialFromConfig(const TrainingConfiguration& config, const LabelPolicy* labels = nullptr,
                                     const std::optional<ModelStageRange>& stage = std::nullopt);

// The shape (rows x values per row) of an Embedding layer's weights file, as
// the layer reads it: a matrix of numbers, or word vectors as text (a word
// and its values per line; word2vec .vec with its header, GloVe .txt).
bool InspectEmbeddingWeightsFile(const std::string& path, size_t& rows, size_t& cols, std::string& error);

// Build only the configured loss. Test and training execution share this so
// reduction, class weights, label smoothing, and BCE pos_weight cannot drift.
// Cross Entropy's class_weight=balanced takes the weights of `labels`, the
// run's label policy (worked out from its Train part, TOFIX242 2.4c); without
// one there is no Train part to count (a compile, a synthetic debug sample)
// and the loss is unweighted. Manual weights are the configuration's own.
std::unique_ptr<Loss> BuildLossFromConfig(
    const TrainingConfiguration& config, const LabelPolicy* labels = nullptr);

// The loss's settings as BuildLossFromConfig resolves them, Cross Entropy's
// balanced class weights from `labels` (the run's label policy) when given.
// A token-tagging or causal-LM policy gives the loss its ignore_index.
ResolvedLossConfiguration ResolveLossConfiguration(
    const TrainingConfiguration& config, const LabelPolicy* labels = nullptr);

// The run's one ignore_index (TOFIX242 2.4f): the target id the loss skips,
// the sequence batcher fills the padded tags (and the positions without a
// next token) with, and the metrics leave out. The loss's ignore_index (Cross
// Entropy, NLL) when it sets one; else the sequence contract's value (the
// NER Sequence Builder's or the Data Loader's); else -100, PyTorch's default.
int RunIgnoreIndex(const TrainingConfiguration& config);

std::unique_ptr<Optimizer> BuildOptimizerFromConfig(
    const TrainingConfiguration& config);

ResolvedOptimizerConfiguration ResolveOptimizerConfiguration(
    const TrainingConfiguration& config);

// Build the narrow executable model interface. Sequential configs wrap the
// existing SequentialModel; configs with graph_op_node_ids use the graph-plan
// executable path. `labels` as BuildLossFromConfig.
BuiltExecutableModel BuildExecutableFromConfig(const TrainingConfiguration& config,
                                               const LabelPolicy* labels = nullptr);

// The layers alone, from a flat input of input_size values: no loss and no
// optimizer (the PPO run's policy and value networks, TOFIX195 S4.3).
BuiltExecutableModel BuildNetworkFromLayers(const std::vector<CompiledLayer>& layers, size_t input_size);

// Builds config's layers one at a time and drops each before the next, so a
// model larger than the device can be looked at: `layer` holds one compiled
// layer's modules only (none for an Output), `provenance` lists them as a
// whole build would, their module_index counted in the whole model. describe:
// one value per compiled layer, or fewer: the walk ends with them. A Dense, a
// Time Distributed or an Embedding without a weights file asked for there is
// not built, only named, for a caller that knows its tensors
// (model_cut_contract.h). Nor is a projection that shares an Embedding's
// table, which has none. False with `error` when a layer does not build.
using BuiltLayerVisitor =
    std::function<void(SequentialModel& layer, const std::vector<BuiltModuleProvenance>& provenance)>;
bool VisitModelLayers(const TrainingConfiguration& config, const std::vector<bool>& describe,
                      const BuiltLayerVisitor& visit, std::string& error);

// While alive, graph compiles and model builds on this thread do not log
// their info lines (the background compile runs after every edit and counts
// parameters, TOFIX123); warnings still log. Other threads are unaffected.
class QuietModelBuildScope {
public:
    QuietModelBuildScope();
    ~QuietModelBuildScope();
    QuietModelBuildScope(const QuietModelBuildScope&) = delete;
    QuietModelBuildScope& operator=(const QuietModelBuildScope&) = delete;

private:
    bool previous_;
};

// Build a graph-plan-backed executable. Used directly by focused graph-runtime
// tests and indirectly by BuildExecutableFromConfig for graph-op configs.
BuiltExecutableModel BuildGraphExecutableFromConfig(const TrainingConfiguration& config,
                                                    const LabelPolicy* labels = nullptr);

} // namespace cyxwiz
