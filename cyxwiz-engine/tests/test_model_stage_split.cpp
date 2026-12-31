// Split equals unsplit (pipeline model parallelism, check 1, one process): a
// layer stack cut into consecutive stages (model_stage.h) trains as the same
// model unsplit does.
//
// A graph compiled as the Engine compiles it (Dense 32->64, ReLU, Dense
// 64->64, ReLU, Dense 64->10, Cross Entropy, Adam) trains 20 steps on fixed
// rows, unsplit with the trainer's own building blocks (ForwardRows,
// StepLossForward, RunObjective, ApplyOptimizerStep), then cut at several
// places (each place between two layers, into three stages and into one a
// layer), each stage starting from the whole model's initial
// weights through the whole model's parameter names: per-step losses, final
// weights and Adam's moments match; the stages' states one after the other
// have the whole model's layout and hash, and written into a whole model
// they are the unsplit run's. A small image graph (Conv2D, ReLU, Flatten,
// Dense) is cut inside its spatial head the same way, and a loss node of
// weight 0.5 trains the stages with that weight. Then each refusal:
// a branched graph, a cut between a tied output projection and its
// Embedding, layers that read padded rows' lengths, cuts outside the
// layers, global-norm clipping, gradient accumulation and weight decay
// exclusions.

#include "../src/core/dataset_batcher.h"
#include "../src/core/executable_model.h"
#include "../src/core/graph_compiler.h"
#include "../src/core/model_builder.h"
#include "../src/core/model_stage.h"
#include "../src/core/model_state_layout.h"
#include "../src/core/optimizer_step.h"
#include "../src/core/sequence_length_readers.h"
#include "../src/core/training_pass.h"
#include "algorithms/arrayfire_backend_utils.h"

#include <cyxwiz/optimizers/optimizer_base.h>
#include <cyxwiz/sequential.h>
#include <cyxwiz/tensor.h>

#include <spdlog/spdlog.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

int failures = 0;

void Check(bool ok, const std::string& what) {
    if (ok) return;
    std::printf("FAIL: %s\n", what.c_str());
    ++failures;
}

constexpr uint64_t kSeed = 20261222;
constexpr size_t kSteps = 20;
constexpr size_t kRows = 16;
constexpr double kTolerance = 1e-6;

// ------------------------------------------------------------------ graphs

gui::NodePin Pin(int id, gui::PinType type, const std::string& name, bool is_input) {
    gui::NodePin pin;
    pin.id = id;
    pin.type = type;
    pin.name = name;
    pin.is_input = is_input;
    return pin;
}

// Pins: inputs id*100+1.., outputs id*100+11..
gui::MLNode Node(int id, gui::NodeType type, const std::string& name, int inputs, int outputs,
                 std::map<std::string, std::string> parameters = {}) {
    gui::MLNode node;
    node.id = id;
    node.type = type;
    node.name = name;
    for (int i = 0; i < inputs; ++i)
        node.inputs.push_back(Pin(id * 100 + 1 + i, gui::PinType::Tensor, "Input " + std::to_string(i + 1), true));
    for (int i = 0; i < outputs; ++i)
        node.outputs.push_back(Pin(id * 100 + 11 + i, gui::PinType::Tensor, "Output " + std::to_string(i + 1), false));
    node.parameters = std::move(parameters);
    return node;
}

gui::NodeLink Link(int from_node, int from_output, int to_node, int to_input) {
    static int next_id = 1;
    gui::NodeLink link;
    link.id = next_id++;
    link.from_node = from_node;
    link.from_pin = from_node * 100 + 11 + from_output;
    link.to_node = to_node;
    link.to_pin = to_node * 100 + 1 + to_input;
    return link;
}

struct Graph {
    std::vector<gui::MLNode> nodes;
    std::vector<gui::NodeLink> links;
};

// Data (1) -> `layers` (in order, each one input) -> the loss (90) -> the
// optimizer (91); the data's labels to the loss's targets.
Graph Stack(const std::string& shape, std::vector<gui::MLNode> layers, gui::NodeType loss_type,
            gui::NodeType optimizer_type) {
    Graph g;
    gui::MLNode data;
    data.id = 1;
    data.type = gui::NodeType::DataInput;
    data.name = "Rows";
    data.outputs = {Pin(111, gui::PinType::Tensor, "Data", false), Pin(112, gui::PinType::Labels, "Labels", false)};
    data.parameters = {{"dataset_name", "stage_rows"}, {"shape", shape}};
    gui::MLNode loss = Node(90, loss_type, "Loss", 0, 0);
    loss.inputs = {Pin(9001, gui::PinType::Tensor, "Predictions", true), Pin(9002, gui::PinType::Labels, "Targets", true)};
    loss.outputs = {Pin(9011, gui::PinType::Loss, "Loss", false)};
    gui::MLNode optimizer = Node(91, optimizer_type, "Optimizer", 0, 0);
    optimizer.inputs = {Pin(9101, gui::PinType::Loss, "Loss", true)};
    int from = 1;
    for (const gui::MLNode& layer : layers) {
        g.links.push_back(Link(from, 0, layer.id, 0));
        from = layer.id;
    }
    g.links.push_back(Link(from, 0, 90, 0));
    g.links.push_back(Link(90, 0, 91, 0));
    gui::NodeLink labels;
    labels.id = 999;
    labels.from_node = 1;
    labels.from_pin = 112;
    labels.to_node = 90;
    labels.to_pin = 9002;
    g.links.push_back(labels);
    g.nodes = {data};
    g.nodes.insert(g.nodes.end(), layers.begin(), layers.end());
    g.nodes.push_back(loss);
    g.nodes.push_back(optimizer);
    return g;
}

cyxwiz::TrainingConfiguration Compile(const Graph& g, const std::string& what) {
    cyxwiz::GraphCompiler compiler;
    cyxwiz::TrainingConfiguration config = compiler.Compile(g.nodes, g.links, true);
    for (const auto& issue : config.issues)
        if (issue.level == cyxwiz::IssueLevel::Error)
            std::printf("  issue: %s: %s\n", issue.node_name.c_str(), issue.message.c_str());
    Check(config.is_valid, what + " compiles");
    return config;
}

cyxwiz::TrainingConfiguration MlpConfig(gui::NodeType optimizer = gui::NodeType::Adam, const char* loss_weight = "1") {
    using gui::NodeType;
    Graph g = Stack("[32]",
                    {Node(2, NodeType::Dense, "Dense A", 1, 1, {{"units", "64"}}),
                     Node(3, NodeType::ReLU, "ReLU A", 1, 1),
                     Node(4, NodeType::Dense, "Dense B", 1, 1, {{"units", "64"}}),
                     Node(5, NodeType::ReLU, "ReLU B", 1, 1),
                     Node(6, NodeType::Dense, "Head", 1, 1, {{"units", "10"}})},
                    NodeType::CrossEntropyLoss, optimizer);
    for (gui::MLNode& node : g.nodes)
        if (node.type == NodeType::CrossEntropyLoss) node.parameters["loss_weight"] = loss_weight;
    return Compile(g, "the Dense stack");
}

// Rows of 32 read as [4, 4, 2] images (the Reshape is the data's shape)
cyxwiz::TrainingConfiguration ImageConfig() {
    using gui::NodeType;
    return Compile(Stack("[32]",
                         {Node(2, NodeType::Reshape, "Image", 1, 1, {{"shape", "4,4,2"}}),
                          Node(3, NodeType::Conv2D, "Conv", 1, 1,
                               {{"filters", "3"}, {"kernel_size", "3"}, {"padding", "same"}}),
                          Node(4, NodeType::ReLU, "ReLU", 1, 1), Node(5, NodeType::Flatten, "Flatten", 1, 1),
                          Node(6, NodeType::Dense, "Head", 1, 1, {{"units", "10"}})},
                         NodeType::CrossEntropyLoss, NodeType::Adam),
                   "the image graph");
}

// ------------------------------------------------------------------ data

// Fixed rows, from a small linear congruential generator (the same numbers
// on every platform), each labelled with its largest of the first `classes`
// features: a task the model can learn.
struct Rows {
    std::vector<cyxwiz::Batch> batches;
};

Rows MakeRows(size_t features, size_t classes) {
    uint64_t state = 0x9E3779B97F4A7C15ull;
    const auto next = [&state] {
        state = state * 6364136223846793005ull + 1442695040888963407ull;
        return static_cast<double>(state >> 11) / static_cast<double>(1ull << 53);
    };
    Rows rows;
    for (size_t s = 0; s < kSteps; ++s) {
        std::vector<float> data(kRows * features);
        std::vector<int32_t> labels(kRows);
        for (float& v : data) v = static_cast<float>(next() * 2.0 - 1.0);
        for (size_t r = 0; r < kRows; ++r) {
            const float* row = data.data() + r * features;
            labels[r] = static_cast<int32_t>(std::max_element(row, row + classes) - row);
        }
        cyxwiz::Batch batch;
        batch.data = cyxwiz::Tensor({kRows, features}, data.data());
        batch.labels = cyxwiz::Tensor({kRows}, labels.data(), cyxwiz::DataType::Int32);
        batch.size = kRows;
        rows.batches.push_back(std::move(batch));
    }
    return rows;
}

cyxwiz::TrainingStepInput StepOf(const cyxwiz::Batch& batch) {
    cyxwiz::TrainingStepInput step;
    step.batch = &batch;
    step.targets = &batch.labels;
    step.size = batch.size;
    return step;
}

float Scalar(const cyxwiz::Tensor& t) { return t.ReadData<float>()[0]; }

std::vector<float> Values(const cyxwiz::Tensor& t) {
    const float* p = t.ReadData<float>();
    return std::vector<float>(p, p + t.NumElements());
}

// A host copy of every parameter: later steps replace the model's tensors
std::map<std::string, cyxwiz::Tensor> Snapshot(cyxwiz::IExecutableModel& model) {
    std::map<std::string, cyxwiz::Tensor> copy;
    for (const auto& [name, tensor] : model.GetParameters()) {
        const std::vector<float> values = Values(tensor);
        copy.emplace(name, cyxwiz::Tensor(tensor.Shape(), values.data()));
    }
    return copy;
}

// The largest difference between two tensors (infinity when shapes differ)
double Worst(const cyxwiz::Tensor& a, const cyxwiz::Tensor& b) {
    if (a.Shape() != b.Shape()) return std::numeric_limits<double>::infinity();
    const std::vector<float> x = Values(a);
    const std::vector<float> y = Values(b);
    double worst = 0.0;
    for (size_t i = 0; i < x.size(); ++i) worst = std::max(worst, std::abs(static_cast<double>(x[i]) - y[i]));
    return worst;
}

// ------------------------------------------------------------------ runs

struct RunResult {
    std::vector<float> losses;
    std::vector<cyxwiz::ModelStateEntry> state;
    std::map<std::string, cyxwiz::Tensor> optimizer_tensors;
    int optimizer_steps = 0;
};

void AddOptimizerState(const cyxwiz::Optimizer& optimizer, RunResult& result, const std::string& what) {
    cyxwiz::OptimizerState state;
    std::string error;
    Check(optimizer.ExportState(state, error), what + ": the optimizer exports its state: " + error);
    for (auto& [name, tensor] : state.tensors) result.optimizer_tensors.emplace(name, tensor);
    result.optimizer_steps = state.step_count;
}

// The whole model, stepped as the trainer steps a window of one batch
RunResult TrainUnsplit(const cyxwiz::TrainingConfiguration& config, const Rows& rows,
                       std::map<std::string, cyxwiz::Tensor>& initial) {
    cyxwiz::SeedCurrentArrayFireRandomEngine(kSeed);
    auto built = cyxwiz::BuildExecutableFromConfig(config);
    Check(built.ok(), "the whole model builds: " + built.error_message);
    RunResult result;
    if (!built.ok()) return result;
    cyxwiz::IExecutableModel& model = *built.model;
    model.SetTraining(true);
    initial = Snapshot(model);
    cyxwiz::AdamRoute route;
    const cyxwiz::RunObjective objective(config, *built.loss, nullptr);
    const float loss_weight = objective.At(0).weight;
    for (const cyxwiz::Batch& batch : rows.batches) {
        const cyxwiz::TrainingStepInput step = StepOf(batch);
        const cyxwiz::Tensor predictions = cyxwiz::ForwardRows(model, config, batch);
        result.losses.push_back(Scalar(cyxwiz::StepLossForward(*built.loss, predictions, step)) * loss_weight);
        objective.Backward(model, {predictions}, step);
        auto gradients = model.GetGradients();
        cyxwiz::OptimizerStepSettings settings = cyxwiz::OptimizerStepSettingsFor(config);
        if (config.optimizer_type == gui::NodeType::Adam) settings.joint_adam = &route;
        cyxwiz::ApplyOptimizerStep(model, *built.optimizer, gradients, settings);
    }
    result.state = model.GetState();
    AddOptimizerState(*built.optimizer, result, "the whole model");
    return result;
}

std::string CutsText(const std::vector<size_t>& cuts) {
    std::string text;
    for (const size_t c : cuts) text += (text.empty() ? "" : ", ") + std::to_string(c);
    return "{" + text + "}";
}

std::vector<cyxwiz::ModelStageRange> RangesOf(const std::vector<size_t>& cuts, size_t layers) {
    std::vector<cyxwiz::ModelStageRange> ranges;
    size_t first = 0;
    for (const size_t c : cuts) {
        ranges.push_back({first, c});
        first = c;
    }
    ranges.push_back({first, layers});
    return ranges;
}

// The stages at `cuts`, each from the whole model's initial weights; checks
// that a stage built on the run's seed already starts there.
struct SplitRun {
    std::vector<std::unique_ptr<cyxwiz::ModelStage>> stages;
    RunResult result;
};

SplitRun TrainSplit(const cyxwiz::TrainingConfiguration& config, const Rows& rows, const std::vector<size_t>& cuts,
                    const std::map<std::string, cyxwiz::Tensor>& initial, const std::string& what) {
    SplitRun run;
    for (const cyxwiz::ModelStageRange& range : RangesOf(cuts, config.layers.size())) {
        // Each stage on the run's seed, as a stage on its own machine starts
        cyxwiz::SeedCurrentArrayFireRandomEngine(kSeed);
        std::string error;
        auto stage = cyxwiz::ModelStage::Build(config, range, error);
        Check(stage != nullptr, what + ": stage " + std::to_string(range.first_layer) + "-" +
                                    std::to_string(range.end_layer) + " builds: " + error);
        if (!stage) return run;
        double worst = 0.0;
        for (const auto& [name, tensor] : stage->Model().GetParameters()) {
            const auto whole = initial.find(name);
            Check(whole != initial.end(), what + ": the stage's " + name + " is a name of the whole model");
            if (whole == initial.end()) continue;
            worst = std::max(worst, Worst(tensor, whole->second));
        }
        Check(worst == 0.0, what + ": stage " + std::to_string(range.first_layer) + "-" +
                                std::to_string(range.end_layer) +
                                " built on the run's seed starts at the whole model's weights (worst " +
                                std::to_string(worst) + ")");
        // The whole model's state through its names: the stage takes its own
        stage->Model().SetParameters(initial);
        stage->Model().SetTraining(true);
        run.stages.push_back(std::move(stage));
    }
    auto& stages = run.stages;
    for (const cyxwiz::Batch& batch : rows.batches) {
        const cyxwiz::TrainingStepInput step = StepOf(batch);
        cyxwiz::Tensor activation = stages.front()->ForwardBatch(batch);
        for (size_t k = 1; k < stages.size(); ++k) activation = stages[k]->Forward(activation);
        const auto last = stages.back()->LossAndBackward(activation, step);
        run.result.losses.push_back(Scalar(last.loss));
        cyxwiz::Tensor gradient = last.input_gradient;
        for (size_t k = stages.size() - 1; k-- > 0;) gradient = stages[k]->Backward(gradient);
        for (auto& stage : stages) stage->Step();
    }
    for (auto& stage : stages) {
        for (auto& entry : stage->Model().GetState()) run.result.state.push_back(std::move(entry));
        AddOptimizerState(stage->StageOptimizer(), run.result, what);
    }
    return run;
}

// print_steps: each step's two losses (the other cuts print their worst)
void Compare(const cyxwiz::TrainingConfiguration& config, const RunResult& whole, const std::vector<size_t>& cuts,
             const std::map<std::string, cyxwiz::Tensor>& initial, const std::string& graph, bool print_steps) {
    const Rows rows = MakeRows(config.input_size, 10);
    const std::string what = graph + " cut at " + CutsText(cuts);
    SplitRun run = TrainSplit(config, rows, cuts, initial, what);
    const RunResult& split = run.result;
    if (run.stages.size() != cuts.size() + 1) return;

    // Per-step losses
    double worst_loss = 0.0;
    Check(split.losses.size() == whole.losses.size(), what + ": as many steps");
    for (size_t s = 0; s < std::min(split.losses.size(), whole.losses.size()); ++s) {
        const double diff = std::abs(static_cast<double>(split.losses[s]) - whole.losses[s]);
        worst_loss = std::max(worst_loss, diff);
        if (print_steps)
            std::printf("    step %2zu  unsplit %.9f  split %.9f  diff %.3g\n", s + 1, whole.losses[s],
                        split.losses[s], diff);
    }
    Check(worst_loss <= kTolerance, what + ": every step's loss matches (worst " + std::to_string(worst_loss) + ")");

    // Final weights, in the whole model's order and names
    double worst_weight = 0.0;
    Check(split.state.size() == whole.state.size(), what + ": the stages hold as many stored tensors as the model");
    for (size_t i = 0; i < std::min(split.state.size(), whole.state.size()); ++i) {
        Check(split.state[i].name == whole.state[i].name && split.state[i].role == whole.state[i].role,
              what + ": stored tensor " + std::to_string(i) + " is " + whole.state[i].name + ", the stages have " +
                  split.state[i].name);
        worst_weight = std::max(worst_weight, Worst(split.state[i].value, whole.state[i].value));
    }
    Check(worst_weight <= kTolerance, what + ": the final weights match (worst " + std::to_string(worst_weight) + ")");

    // Adam's moments and per-parameter steps, merged over the stages
    double worst_moment = 0.0;
    Check(split.optimizer_tensors.size() == whole.optimizer_tensors.size(),
          what + ": the stages' optimizers hold the whole optimizer's state tensors (" +
              std::to_string(split.optimizer_tensors.size()) + " of " +
              std::to_string(whole.optimizer_tensors.size()) + ")");
    for (const auto& [name, tensor] : whole.optimizer_tensors) {
        const auto found = split.optimizer_tensors.find(name);
        Check(found != split.optimizer_tensors.end(), what + ": a stage's optimizer holds " + name);
        if (found == split.optimizer_tensors.end()) continue;
        if (tensor.GetDataType() == cyxwiz::DataType::Float32 && found->second.GetDataType() == cyxwiz::DataType::Float32)
            worst_moment = std::max(worst_moment, Worst(found->second, tensor));
        else
            Check(found->second.GetDataType() == tensor.GetDataType() && found->second.Shape() == tensor.Shape(),
                  what + ": " + name + " has the whole optimizer's type and shape");
    }
    Check(split.optimizer_steps == whole.optimizer_steps,
          what + ": each stage's optimizer took the whole one's steps");
    Check(worst_moment <= kTolerance, what + ": Adam's moments match (worst " + std::to_string(worst_moment) + ")");

    // The stages' states one after the other: the whole model's layout
    cyxwiz::ModelStateLayout whole_layout, merged_layout;
    std::string error;
    Check(cyxwiz::DescribeModelState(whole.state, whole_layout, error), what + ": the whole layout: " + error);
    Check(cyxwiz::DescribeModelState(split.state, merged_layout, error), what + ": the merged layout: " + error);
    bool same_segments = whole_layout.segments.size() == merged_layout.segments.size();
    for (size_t i = 0; same_segments && i < whole_layout.segments.size(); ++i) {
        const auto& a = whole_layout.segments[i];
        const auto& b = merged_layout.segments[i];
        same_segments = a.name == b.name && a.shape == b.shape && a.role == b.role && a.offset == b.offset &&
                        a.exchanged_offset == b.exchanged_offset;
    }
    Check(same_segments && merged_layout.total_count == whole_layout.total_count &&
              merged_layout.exchanged_count == whole_layout.exchanged_count,
          what + ": the merged state has the whole model's segments");
    Check(!whole_layout.hash.empty() && merged_layout.hash == whole_layout.hash,
          what + ": the merged state has the whole model's layout hash");

    // Each stage's values (ReadModelState on its own layout), one after the
    // other, written into a whole model built anew: the unsplit run's weights
    std::vector<float> merged_values;
    for (auto& stage : run.stages) {
        cyxwiz::ModelStateLayout layout;
        std::vector<float> values;
        Check(cyxwiz::DescribeModelState(stage->Model(), layout, error) &&
                  cyxwiz::ReadModelState(stage->Model(), layout, true, values, error),
              what + ": a stage's state reads: " + error);
        merged_values.insert(merged_values.end(), values.begin(), values.end());
    }
    auto fresh = cyxwiz::BuildExecutableFromConfig(config);
    Check(fresh.ok(), what + ": a whole model builds anew");
    if (fresh.ok()) {
        cyxwiz::ModelStateLayout fresh_layout;
        Check(cyxwiz::DescribeModelState(*fresh.model, fresh_layout, error) && fresh_layout.hash == whole_layout.hash,
              what + ": the new whole model has the layout");
        Check(cyxwiz::WriteModelState(*fresh.model, fresh_layout, merged_values, true, error),
              what + ": the merged stage values write into the whole model: " + error);
        const auto written = fresh.model->GetState();
        double worst = 0.0;
        for (size_t i = 0; i < std::min(written.size(), whole.state.size()); ++i)
            worst = std::max(worst, Worst(written[i].value, whole.state[i].value));
        Check(written.size() == whole.state.size() && worst <= kTolerance,
              what + ": the whole model holds the unsplit run's weights (worst " + std::to_string(worst) + ")");
    }

    const bool exact = worst_loss == 0.0 && worst_weight == 0.0 && worst_moment == 0.0;
    std::printf("  %s: %zu stages, %zu steps; worst loss %.3g, weight %.3g, moment %.3g (%s); layout hash %s\n",
                what.c_str(), run.stages.size(), split.losses.size(), worst_loss, worst_weight, worst_moment,
                exact ? "bit for bit" : "within 1e-6", merged_layout.hash.substr(0, 16).c_str());
}

void CheckSplitEqualsUnsplit(const cyxwiz::TrainingConfiguration& config, const std::string& graph,
                             const std::vector<std::vector<size_t>>& cut_sets) {
    if (!config.is_valid) return;
    std::string layers;
    for (const auto& layer : config.layers) layers += (layers.empty() ? "" : ", ") + layer.name;
    std::printf("%s: %zu layers (%s), input %zu\n", graph.c_str(), config.layers.size(), layers.c_str(),
                config.input_size);
    const Rows rows = MakeRows(config.input_size, 10);
    std::map<std::string, cyxwiz::Tensor> initial;
    const RunResult whole = TrainUnsplit(config, rows, initial);
    if (whole.losses.size() != kSteps) return;
    const auto mean = [](auto first, auto last) {
        double sum = 0.0;
        for (auto it = first; it != last; ++it) sum += *it;
        return sum / static_cast<double>(last - first);
    };
    const double early = mean(whole.losses.begin(), whole.losses.begin() + 5);
    const double late = mean(whole.losses.end() - 5, whole.losses.end());
    Check(late < early, graph + ": the unsplit run learns (mean loss of the first 5 steps " + std::to_string(early) +
                            ", of the last 5 " + std::to_string(late) + ")");
    for (size_t c = 0; c < cut_sets.size(); ++c) Compare(config, whole, cut_sets[c], initial, graph, c == 0);
}

// A projection that shares its Embedding's table, both in one stage or both
// before it: the stage has the whole model's names and starting values.
void CheckTiedStages() {
    using gui::NodeType;
    const auto layer = [](NodeType type, const char* name, std::map<std::string, std::string> parameters) {
        cyxwiz::CompiledLayer compiled;
        compiled.type = type;
        compiled.name = name;
        compiled.parameters = std::move(parameters);
        return compiled;
    };
    cyxwiz::TrainingConfiguration config;
    config.input_size = 6;
    config.layers = {layer(NodeType::ReLU, "Ids", {}),
                     layer(NodeType::Embedding, "Embed", {{"num_embeddings", "20"}, {"embedding_dim", "8"}}),
                     layer(NodeType::LayerNorm, "Norm", {}),
                     layer(NodeType::TimeDistributed, "Tied head", {{"units", "20"}, {"tie_embedding", "true"}}),
                     layer(NodeType::TimeDistributed, "Classes", {{"units", "4"}})};
    const auto build = [&config](const std::optional<cyxwiz::ModelStageRange>& stage) {
        cyxwiz::SeedCurrentArrayFireRandomEngine(kSeed);
        return cyxwiz::BuildSequentialFromConfig(config, nullptr, stage);
    };
    const auto whole = build(std::nullopt);
    Check(whole.ok(), "the tied model builds: " + whole.error_message);
    if (!whole.ok()) return;
    const auto values = whole.model->GetParameters();
    const std::vector<std::pair<cyxwiz::ModelStageRange, std::set<std::string>>> stages{
        {{1, 4}, {"layer1.weight", "layer2.beta", "layer2.gamma"}}, {{4, 5}, {"layer4.weight", "layer4.bias"}}};
    for (const auto& [range, names] : stages) {
        const std::string what = "layers " + std::to_string(range.first_layer) + " to " + std::to_string(range.end_layer) +
                                 " of the tied model";
        const auto stage = build(range);
        Check(stage.ok(), what + " build: " + stage.error_message);
        if (!stage.ok()) continue;
        Check(stage.model->FirstModuleIndex() == range.first_layer && stage.module_provenance.front().module_index == range.first_layer,
              what + ": its first module is the whole model's");
        std::set<std::string> held;
        for (const auto& [name, tensor] : stage.model->GetParameters()) {
            held.insert(name);
            const auto found = values.find(name);
            Check(found != values.end() && Worst(tensor, found->second) == 0.0, what + ": " + name + " starts as the whole model's");
        }
        Check(held == names, what + ": it holds its own tensors, the shared table once");
    }
    const auto apart = build(cyxwiz::ModelStageRange{3, 5});
    Check(!apart.ok() && apart.error_message.find("an Embedding in an earlier stage") != std::string::npos,
          "a tied projection without its Embedding does not build (" + apart.error_message + ")");
    std::printf("a tied projection in one stage with its Embedding: checked\n");
}

// ------------------------------------------------------------------ refusals

void CheckRefused(const cyxwiz::TrainingConfiguration& config, const cyxwiz::ModelStageRange& range,
                  const std::string& expected, const std::string& what) {
    std::string error;
    const auto stage = cyxwiz::ModelStage::Build(config, range, error);
    Check(stage == nullptr, what + ": refused");
    Check(error.find(expected) != std::string::npos,
          what + ": the refusal says '" + expected + "' (got: '" + error + "')");
    std::printf("  refused, %s: %s\n", what.c_str(), error.c_str());
}

void CheckRefusals(const cyxwiz::TrainingConfiguration& mlp) {
    using gui::NodeType;
    std::printf("refusals\n");

    // A branched graph: Dense A feeds two Dense layers merged by Add
    {
        Graph g = Stack("[32]", {Node(2, NodeType::Dense, "Dense A", 1, 1, {{"units", "16"}})},
                        NodeType::CrossEntropyLoss, NodeType::Adam);
        g.nodes.push_back(Node(3, NodeType::Dense, "Left", 1, 1, {{"units", "16"}}));
        g.nodes.push_back(Node(4, NodeType::Dense, "Right", 1, 1, {{"units", "16"}}));
        g.nodes.push_back(Node(5, NodeType::Add, "Merge", 2, 1));
        g.nodes.push_back(Node(6, NodeType::Dense, "Head", 1, 1, {{"units", "10"}}));
        // Dense A -> Left, Right -> Merge -> Head -> the loss
        g.links.erase(std::remove_if(g.links.begin(), g.links.end(),
                                     [](const gui::NodeLink& l) { return l.from_node == 2 && l.to_node == 90; }),
                      g.links.end());
        g.links.push_back(Link(2, 0, 3, 0));
        g.links.push_back(Link(2, 0, 4, 0));
        g.links.push_back(Link(3, 0, 5, 0));
        g.links.push_back(Link(4, 0, 5, 1));
        g.links.push_back(Link(5, 0, 6, 0));
        g.links.push_back(Link(6, 0, 90, 0));
        const auto branched = Compile(g, "the branched graph");
        Check(branched.RunsOnGraphRuntime(), "the branched graph runs on the graph runtime");
        if (branched.is_valid) CheckRefused(branched, {0, 1}, "only a plain layer stack", "a branched graph");
    }

    // A tied output projection in a later stage than its Embedding
    {
        cyxwiz::TrainingConfiguration tied;
        cyxwiz::CompiledLayer embedding;
        embedding.type = NodeType::Embedding;
        embedding.name = "Embed";
        embedding.parameters = {{"num_embeddings", "20"}, {"embedding_dim", "8"}};
        cyxwiz::CompiledLayer norm;
        norm.type = NodeType::LayerNorm;
        norm.name = "Norm";
        cyxwiz::CompiledLayer projection;
        projection.type = NodeType::TimeDistributed;
        projection.name = "Tied head";
        projection.parameters = {{"units", "20"}, {"tie_embedding", "true"}};
        tied.layers = {embedding, norm, projection};
        tied.input_size = 6;
        CheckRefused(tied, {0, 2}, "'Tied head' shares the table of 'Embed': both must be in one part",
                     "a cut between the Embedding and its tied projection (first stage)");
        CheckRefused(tied, {1, 3}, "'Tied head' shares the table of 'Embed': both must be in one part",
                     "a cut between the Embedding and its tied projection (last stage)");
    }

    // Layers that read padded rows' lengths: Embedding -> LSTM -> Dense on padded tokens
    {
        auto tokens = Compile(Stack("[6]",
                                    {Node(2, NodeType::Embedding, "Embed", 1, 1,
                                          {{"num_embeddings", "20"}, {"embedding_dim", "8"}}),
                                     Node(3, NodeType::LSTM, "Recurrent", 1, 1,
                                          {{"hidden_size", "4"}, {"num_layers", "1"}, {"return_sequences", "false"}}),
                                     Node(4, NodeType::Dense, "Head", 1, 1, {{"units", "2"}})},
                                    NodeType::MSELoss, NodeType::SGD),
                              "the token graph");
        tokens.token_padding = cyxwiz::TokenPadding{0};
        const auto reads = cyxwiz::LayersReadingSequenceLengths(tokens);
        Check(std::find(reads.begin(), reads.end(), true) != reads.end(), "the LSTM reads the padded rows' lengths");
        if (tokens.is_valid) CheckRefused(tokens, {0, 2}, "reads padded rows' lengths", "layers that read lengths");
    }

    // Cuts outside the layers
    CheckRefused(mlp, {3, 3}, "are not a range", "an empty stage");
    CheckRefused(mlp, {4, 2}, "are not a range", "a stage that ends before it starts");
    CheckRefused(mlp, {2, 9}, "are not a range", "a stage past the last layer");

    // Global-norm clipping, gradient accumulation, weight decay exclusions
    {
        auto clipped = mlp;
        clipped.grad_clip_norm = 1.0f;
        CheckRefused(clipped, {0, 2}, "gradient clipping by global norm", "global-norm clipping");
        std::string error;
        cyxwiz::SeedCurrentArrayFireRandomEngine(kSeed);
        Check(cyxwiz::ModelStage::Build(clipped, {0, clipped.layers.size()}, error) != nullptr,
              "the whole model as one stage clips as the trainer does: " + error);
        auto accumulated = mlp;
        accumulated.grad_accum_steps = 4;
        CheckRefused(accumulated, {2, 5}, "gradient accumulation", "gradient accumulation");
        auto excluded = mlp;
        excluded.weight_decay_exclude = "norms_and_biases";
        CheckRefused(excluded, {2, 5}, "weight decay exclusions", "weight decay exclusions");
    }
}

}  // namespace

int main() {
    const cyxwiz::QuietModelBuildScope quiet;
    spdlog::set_level(spdlog::level::warn);
    try {
        const cyxwiz::TrainingConfiguration mlp = MlpConfig();
        // Layers: 0 Dense A, 1 ReLU A, 2 Dense B, 3 ReLU B, 4 Head
        CheckSplitEqualsUnsplit(mlp, "Dense stack", {{1}, {2}, {3}, {4}, {2, 4}, {1, 2, 3, 4}});
        // Layers: 0 Conv, 1 ReLU, 2 Flatten, 3 Head (the second stage takes [4, 4, 3] images)
        CheckSplitEqualsUnsplit(ImageConfig(), "image graph", {{1}, {2}, {3}, {1, 2, 3}});
        // SGD: Adam's step hardly changes with the size of the gradients
        const cyxwiz::TrainingConfiguration weighted = MlpConfig(gui::NodeType::SGD, "0.5");
        Check(cyxwiz::RunLosses(weighted).front().weight == 0.5f, "the loss node's weight is compiled");
        CheckSplitEqualsUnsplit(weighted, "a loss of weight 0.5", {{2}});
        CheckTiedStages();
        if (mlp.is_valid) CheckRefusals(mlp);
    } catch (const std::exception& e) {
        std::printf("FAIL: the test threw: %s\n", e.what());
        return 1;
    }

    if (failures > 0) {
        std::printf("%d check(s) failed\n", failures);
        return 1;
    }
    std::printf("split equals unsplit: all checks passed\n");
    return 0;
}
