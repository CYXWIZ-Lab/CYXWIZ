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
// weight 0.5 trains the stages with that weight.
//
// A batch in pieces (StagePiece): PyTorch's own gradient accumulation gives the
// same losses and parameters, with class weights, ignored labels (a piece of
// nothing else too) and a batch whose last piece is shorter; the model in parts
// trains bit for bit as in one part, however forwards and backwards alternate;
// in pieces it trains as whole, within rounding; a batch that counts nothing
// ends as it does whole; and a piece out of turn is refused. What crosses the
// cuts as 16-bit values (half_values.h): the packing has PyTorch's bits, and the
// parts train as PyTorch does with the same rounding at the cut. Then each refusal:
// a branched graph, a cut between a tied output projection and its
// Embedding, layers that read padded rows' lengths, cuts outside the
// layers, global-norm clipping, gradient accumulation and weight decay
// exclusions.

#include "../src/core/dataset_batcher.h"
#include "../src/core/executable_model.h"
#include "../src/core/graph_compiler.h"
#include "../src/core/half_values.h"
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

#include <arrayfire.h>
#include <nlohmann/json.hpp>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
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

// The larger one; what is not a number is infinitely far (std::max passes it over)
double Further(double worst, double difference) {
    return std::isnan(difference) ? std::numeric_limits<double>::infinity() : std::max(worst, difference);
}

// The largest difference between two tensors (infinity when shapes differ)
double Worst(const cyxwiz::Tensor& a, const cyxwiz::Tensor& b) {
    if (a.Shape() != b.Shape()) return std::numeric_limits<double>::infinity();
    const std::vector<float> x = Values(a);
    const std::vector<float> y = Values(b);
    double worst = 0.0;
    for (size_t i = 0; i < x.size(); ++i) worst = Further(worst, std::abs(static_cast<double>(x[i]) - y[i]));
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
        run.result.losses.push_back(static_cast<float>(last.loss.batch_loss));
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
        worst_loss = Further(worst_loss, diff);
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

// ------------------------------------------------------------------ pieces

using Stages = std::vector<std::unique_ptr<cyxwiz::ModelStage>>;

// How the forwards and backwards of a step's pieces alternate
enum class Order { BackAtOnce, OneAhead, AllForwardFirst };

// The model's parts at `cuts`, for batches in `pieces` pieces; with the whole
// model's weights in `start` (empty: as built).
Stages BuildStages(const cyxwiz::TrainingConfiguration& config, const std::vector<size_t>& cuts, size_t pieces,
                   const std::map<std::string, cyxwiz::Tensor>& start = {}) {
    Stages stages;
    for (const cyxwiz::ModelStageRange& range : RangesOf(cuts, config.layers.size())) {
        cyxwiz::SeedCurrentArrayFireRandomEngine(kSeed);
        std::string error;
        auto stage = cyxwiz::ModelStage::Build(config, range, error, nullptr, pieces);
        if (!stage) throw std::runtime_error("a stage does not build: " + error);
        if (!start.empty()) stage->Model().SetParameters(start);
        stage->Model().SetTraining(true);
        stages.push_back(std::move(stage));
    }
    return stages;
}

// One batch through the stages, a piece at a time, and the optimizer step
// What a tensor is after it crossed a cut
using Crossing = std::function<cyxwiz::Tensor(const cyxwiz::Tensor&)>;
cyxwiz::Tensor AsItIs(const cyxwiz::Tensor& tensor) { return tensor; }

cyxwiz::Tensor AsHalfValues(const cyxwiz::Tensor& tensor) {
    const std::vector<float> values = Values(tensor);
    const auto packed = cyxwiz::PackHalf({reinterpret_cast<const char*>(values.data()), values.size() * sizeof(float)});
    const std::string floats = cyxwiz::UnpackHalf(packed.bytes, packed.exponent);
    return cyxwiz::Tensor(tensor.Shape(), floats.data());
}

cyxwiz::StageLoss StepInPieces(Stages& stages, const cyxwiz::Batch& batch, Order order, const Crossing& crossing = AsItIs) {
    const size_t count = stages.front()->PiecesOf(batch.size);
    const size_t last = stages.size() - 1;
    std::vector<cyxwiz::Tensor> gradients;  // what the last stage gave back, a piece
    cyxwiz::StageLoss loss;
    size_t back = 0;
    const auto backward = [&] {
        const cyxwiz::StagePiece piece{back + 1, count};
        cyxwiz::Tensor gradient = gradients[back++];
        for (size_t k = last; k-- > 0;) gradient = stages[k]->Backward(crossing(gradient), piece, piece.IsLast() ? loss.divisor : std::nan(""));
    };
    for (size_t p = 1; p <= count; ++p) {
        const cyxwiz::StagePiece piece{p, count};
        cyxwiz::Tensor activation = stages.front()->ForwardBatch(batch, piece);
        for (size_t k = 1; k <= last; ++k) activation = stages[k]->Forward(crossing(activation), piece);
        const cyxwiz::Tensor targets = count == 1 ? batch.labels : stages.front()->RowsOf(batch.labels, piece);
        cyxwiz::TrainingStepInput step;
        step.targets = &targets;
        step.size = targets.Shape()[0];
        const auto trained = stages.back()->LossAndBackward(activation, step, piece);
        loss = trained.loss;
        gradients.push_back(trained.input_gradient);
        if (order == Order::BackAtOnce || (order == Order::OneAhead && p > 1)) backward();
    }
    while (back < count) backward();
    for (auto& stage : stages) stage->Step();
    return loss;
}

std::map<std::string, std::vector<float>> ParametersOf(Stages& stages) {
    std::map<std::string, std::vector<float>> all;
    for (auto& stage : stages)
        for (const auto& [name, tensor] : stage->Model().GetParameters()) all[name] = Values(tensor);
    return all;
}

double Worst(const std::map<std::string, std::vector<float>>& a, const std::map<std::string, std::vector<float>>& b) {
    double worst = a.size() == b.size() && !a.empty() ? 0.0 : std::numeric_limits<double>::infinity();
    for (const auto& [name, values] : a) {
        const auto other = b.find(name);
        if (other == b.end() || other->second.size() != values.size()) return std::numeric_limits<double>::infinity();
        for (size_t i = 0; i < values.size(); ++i)
            worst = Further(worst, std::abs(static_cast<double>(values[i]) - other->second[i]));
    }
    return worst;
}

struct PiecesRun {
    std::vector<double> losses;
    std::map<std::string, std::vector<float>> parameters;
};

PiecesRun TrainInPieces(const cyxwiz::TrainingConfiguration& config, const Rows& rows, const std::vector<size_t>& cuts,
                        size_t pieces, Order order) {
    Stages stages = BuildStages(config, cuts, pieces);
    PiecesRun run;
    for (const cyxwiz::Batch& batch : rows.batches) run.losses.push_back(StepInPieces(stages, batch, order).batch_loss);
    run.parameters = ParametersOf(stages);
    return run;
}

double Worst(const std::vector<double>& a, const std::vector<double>& b) {
    double worst = a.size() == b.size() && !a.empty() ? 0.0 : std::numeric_limits<double>::infinity();
    for (size_t i = 0; i < std::min(a.size(), b.size()); ++i) worst = Further(worst, std::abs(a[i] - b[i]));
    return worst;
}

// Parts against one part, the same pieces; and the pieces against the batch
// whole, within `rounding`.
void CheckPieces(cyxwiz::TrainingConfiguration config, const std::string& graph, const std::vector<std::vector<size_t>>& cut_sets,
                 double rounding) {
    if (!config.is_valid) return;
    config.batch_size = static_cast<int>(kRows);
    const Rows rows = MakeRows(config.input_size, 10);
    const PiecesRun whole_batch = TrainInPieces(config, rows, {}, 1, Order::BackAtOnce);
    // The CPU gives the same values every time; a graphics card's may differ in the last bit.
    const double exact = af::getActiveBackend() == AF_BACKEND_CPU ? 0.0 : kTolerance;
    for (const size_t pieces : {size_t{2}, size_t{4}}) {
        const std::string what = graph + " in " + std::to_string(pieces) + " pieces";
        const PiecesRun one_part = TrainInPieces(config, rows, {}, pieces, Order::BackAtOnce);
        const double loss = Worst(one_part.losses, whole_batch.losses), value = Worst(one_part.parameters, whole_batch.parameters);
        std::printf("  %s: after %zu steps the worst loss is %.3g and the worst value %.3g from the whole batch's\n", what.c_str(),
                    one_part.losses.size(), loss, value);
        Check(loss <= rounding && value <= rounding, what + ": trains as the whole batch does, within rounding");
        Check(value > 0.0, what + ": the batch was cut (its sums are rounded in another order)");
        for (const auto& cuts : cut_sets)
            for (const Order order : {Order::BackAtOnce, Order::OneAhead, Order::AllForwardFirst}) {
                const PiecesRun parts = TrainInPieces(config, rows, cuts, pieces, order);
                Check(Worst(parts.losses, one_part.losses) <= exact && Worst(parts.parameters, one_part.parameters) <= exact,
                      what + ", cut at " + CutsText(cuts) + ", order " + std::to_string(static_cast<int>(order)) +
                          ": trains as one part does (worst value " + std::to_string(Worst(parts.parameters, one_part.parameters)) + ")");
            }
    }
}

// Dense 6 -> 5, ReLU, Dense 5 -> 3 with the loss of a case of the PyTorch fixture
cyxwiz::TrainingConfiguration TorchConfig(const nlohmann::json& example) {
    using gui::NodeType;
    const bool adam = example.at("optimizer") == "Adam";
    auto config = Compile(Stack("[6]",
                                {Node(2, NodeType::Dense, "Dense A", 1, 1, {{"units", "5"}}), Node(3, NodeType::ReLU, "ReLU", 1, 1),
                                 Node(4, NodeType::Dense, "Classes", 1, 1, {{"units", "3"}})},
                                NodeType::CrossEntropyLoss, adam ? NodeType::Adam : NodeType::SGD),
                          "the PyTorch graph");
    config.loss_params = {{"ignore_index", "-100"}, {"reduction", example.at("reduction").get<std::string>()}};
    if (!example.at("class_weights").is_null()) config.loss_params["class_weights"] = example.at("class_weights").dump();
    config.batch_size = 8;
    config.learning_rate = adam ? 0.01f : 0.1f;
    config.weight_decay = adam ? 0.0f : 0.01f;
    config.momentum = 0.0f;
    return config;
}

std::map<std::string, cyxwiz::Tensor> TorchParameters(const nlohmann::json& parameters) {
    std::map<std::string, cyxwiz::Tensor> start;
    for (const auto& [name, values] : parameters.items()) {
        const auto numbers = values.get<std::vector<float>>();
        const size_t out = name.rfind("layer0", 0) == 0 ? 5 : 3;
        const bool bias = name.find("bias") != std::string::npos;
        start.emplace(name, cyxwiz::Tensor(bias ? std::vector<size_t>{out} : std::vector<size_t>{out, numbers.size() / out}, numbers.data()));
    }
    return start;
}

// How far a case's steps in 4 pieces are from PyTorch's, the model cut at each of `cut_sets`
struct FromTorch {
    double loss = 0.0;
    double value = 0.0;
};

FromTorch StepsFromTorch(const nlohmann::json& fixture, const nlohmann::json& example, const nlohmann::json& start,
                         const std::vector<std::vector<size_t>>& cut_sets, const Crossing& crossing) {
    FromTorch worst;
    const auto name = example.at("name").get<std::string>();
    const auto config = TorchConfig(example);
    if (!config.is_valid) return {std::numeric_limits<double>::infinity(), std::numeric_limits<double>::infinity()};
    const auto features = fixture.at("features").get<std::vector<std::vector<float>>>();
    const auto sizes = fixture.at("batch_sizes").get<std::vector<size_t>>();
    const auto labels = example.at("labels").get<std::vector<int32_t>>();
    for (const auto& cuts : cut_sets) {
        Stages stages = BuildStages(config, cuts, 4, TorchParameters(start));
        size_t row = 0;
        for (size_t s = 0; s < sizes.size(); ++s) {
            std::vector<float> flat;
            for (size_t r = 0; r < sizes[s]; ++r) flat.insert(flat.end(), features[row + r].begin(), features[row + r].end());
            cyxwiz::Batch batch;
            batch.data = cyxwiz::Tensor({sizes[s], 6}, flat.data());
            batch.labels = cyxwiz::Tensor({sizes[s]}, labels.data() + row, cyxwiz::DataType::Int32);
            batch.size = sizes[s];
            row += sizes[s];
            const auto loss = StepInPieces(stages, batch, cuts.size() == 2 ? Order::AllForwardFirst : Order::OneAhead, crossing);
            const auto& truth = example.at("steps").at(s);
            worst.loss = Further(worst.loss, std::abs(loss.batch_loss - truth.at("loss").get<double>()));
            Check(loss.divisor == (example.at("reduction") == "sum" ? 1.0 : truth.at("counted").get<double>()),
                  name + ": the divisor is what the batch counts (" + std::to_string(loss.divisor) + ")");
            std::map<std::string, std::vector<float>> expected;
            for (const auto& [parameter, values] : truth.at("parameters").items()) expected[parameter] = values.get<std::vector<float>>();
            worst.value = std::max(worst.value, Worst(ParametersOf(stages), expected));
        }
    }
    return worst;
}

// Values of up to about 5 in float32, three steps
constexpr double kTorchLoss = 2e-6, kTorchValue = 1e-6;

void CheckAgainstTorch() {
    std::ifstream file(CYXWIZ_BATCH_PIECES_FIXTURE);
    const auto fixture = nlohmann::json::parse(file);
    std::printf("against PyTorch %s, 4 pieces\n", fixture.at("torch").get<std::string>().c_str());
    for (const auto& example : fixture.at("cases")) {
        const auto name = example.at("name").get<std::string>();
        const FromTorch worst = StepsFromTorch(fixture, example, fixture.at("start"), {{}, {1}, {2}, {1, 2}}, AsItIs);
        std::printf("  %s: worst loss %.3g, worst parameter %.3g\n", name.c_str(), worst.loss, worst.value);
        Check(worst.loss <= kTorchLoss && worst.value <= kTorchValue, name + ": the steps are PyTorch's");
    }
}

// 16-bit values: their bits, and what comes back
void CheckHalfPacking(const nlohmann::json& packing) {
    for (const auto& example : packing) {
        const auto name = "16-bit values, " + example.at("name").get<std::string>();
        const auto floats = example.at("floats").get<std::vector<uint32_t>>();
        const auto halves = example.at("halves").get<std::vector<uint32_t>>();
        const auto back = example.at("back").get<std::vector<uint32_t>>();
        const auto packed = cyxwiz::PackHalf({reinterpret_cast<const char*>(floats.data()), floats.size() * sizeof(uint32_t)});
        Check(packed.exponent == example.at("exponent").get<int>(), name + ": the exponent (" + std::to_string(packed.exponent) + ")");
        Check(packed.exponent >= cyxwiz::kLeastHalfExponent && packed.exponent <= cyxwiz::kMostHalfExponent, name + ": an exponent a receiver takes");
        const std::string unpacked = cyxwiz::UnpackHalf(packed.bytes, packed.exponent);
        Check(packed.bytes.size() == floats.size() * 2 && unpacked.size() == floats.size() * 4, name + ": 2 bytes a value, and 4 again");
        if (packed.bytes.size() != floats.size() * 2 || unpacked.size() != floats.size() * 4) continue;
        for (size_t i = 0; i < floats.size(); ++i) {
            uint16_t half = 0;
            uint32_t value = 0;
            std::memcpy(&half, packed.bytes.data() + i * sizeof half, sizeof half);
            std::memcpy(&value, unpacked.data() + i * sizeof value, sizeof value);
            // Any bits that say "not a number" will do
            const bool nan = (floats[i] & 0x7fffffffu) > 0x7f800000u;
            Check(nan ? (half & 0x7fffu) > 0x7c00u && (value & 0x7fffffffu) > 0x7f800000u : half == halves[i] && value == back[i],
                  name + ": value " + std::to_string(i) + " has PyTorch's bits");
        }
    }
    Check(cyxwiz::PackHalf({}).bytes.empty() && cyxwiz::UnpackHalf({}, 0).empty(), "no values: no bytes");
}

void CheckRoundingAtTheCut() {
    std::ifstream file(CYXWIZ_CUT_ROUNDING_FIXTURE);
    const auto fixture = nlohmann::json::parse(file);
    CheckHalfPacking(fixture.at("packing"));
    std::printf("16-bit values at the cuts, against PyTorch %s\n", fixture.at("torch").get<std::string>().c_str());
    const std::vector<std::vector<size_t>> cut_sets = {{1}, {2}, {1, 2}};  // the values are the same on both sides of the ReLU
    for (const auto& example : fixture.at("cases")) {
        const auto name = example.at("name").get<std::string>();
        const FromTorch worst = StepsFromTorch(fixture, example, example.at("start"), cut_sets, AsHalfValues);
        const FromTorch plain = StepsFromTorch(fixture, example, example.at("start"), cut_sets, AsItIs);
        std::printf("  %s: worst loss %.3g, worst parameter %.3g (%.3g without rounding)\n", name.c_str(), worst.loss, worst.value, plain.value);
        Check(worst.loss <= kTorchLoss && worst.value <= kTorchValue, name + ", rounded at the cut: the steps are PyTorch's");
        Check(plain.value > 2 * kTorchValue, name + ": without the rounding they would not be");
    }
}

// Every label ignored, in every piece: the step ends as the same batch's whole.
void CheckNothingCounts() {
    auto config = MlpConfig(gui::NodeType::SGD);
    if (!config.is_valid) return;
    config.batch_size = static_cast<int>(kRows);
    config.loss_params["ignore_index"] = "-100";
    config.weight_decay = 0.01f;  // so that the step is seen
    Rows rows = MakeRows(config.input_size, 10);
    cyxwiz::Batch& batch = rows.batches.front();
    const std::vector<int32_t> ignored(kRows, -100);
    batch.labels = cyxwiz::Tensor({kRows}, ignored.data(), cyxwiz::DataType::Int32);
    const auto train = [&](size_t pieces, const std::vector<size_t>& cuts, cyxwiz::StageLoss& loss) {
        Stages stages = BuildStages(config, cuts, pieces);
        const auto before = ParametersOf(stages);
        loss = StepInPieces(stages, batch, Order::AllForwardFirst);
        const auto after = ParametersOf(stages);
        Check(Worst(before, after) > 0.0, "the optimizer stepped");
        return after;
    };
    cyxwiz::StageLoss whole, cut;
    const auto expected = train(1, {2}, whole);
    Check(std::isnan(whole.batch_loss) && whole.divisor == 1.0, "a whole batch that counts nothing has no loss");
    for (const auto& cuts : std::vector<std::vector<size_t>>{{}, {2}, {1, 3}}) {
        const auto values = train(4, cuts, cut);
        Check(Worst(values, expected) == 0.0, "a batch that counts nothing steps in pieces as it does whole (worst " +
                                                  std::to_string(Worst(values, expected)) + ")");
        Check(std::isnan(cut.batch_loss) && cut.divisor == 1.0 && cut.counted == 0.0 && cut.sum == 0.0,
              "and says so: no loss, nothing counted, a divisor of 1");
    }
    std::printf("a batch that counts nothing: as whole, in parts and pieces\n");
}

// A call out of turn throws its reason and leaves the step as it was.
void CheckPieceOrder() {
    auto config = MlpConfig();
    if (!config.is_valid) return;
    config.batch_size = static_cast<int>(kRows);
    const Rows rows = MakeRows(config.input_size, 10);
    const cyxwiz::Batch& batch = rows.batches.front();
    const auto refused = [](const auto& call, const std::string& words, const std::string& what) {
        std::string said;
        try {
            call();
        } catch (const std::exception& e) {
            said = e.what();
        }
        Check(said.find(words) != std::string::npos, what + ": refused with '" + words + "' (got: '" + said + "')");
    };
    Stages stages = BuildStages(config, {2}, 4);
    cyxwiz::ModelStage &first = *stages[0], &last = *stages[1];
    Check(first.RowsPerPiece() == 4 && first.PiecesOf(16) == 4 && first.PiecesOf(13) == 4 && first.PiecesOf(9) == 3 && first.PiecesOf(1) == 1,
          "a shorter batch has fewer pieces of the same size");
    Check(first.InFlight().pieces == 0, "no step is in flight");
    const cyxwiz::Tensor gradient = cyxwiz::Tensor::Ones({4, 64});
    refused([&] { first.Backward(gradient, {1, 4}); }, "before its forward", "a backward without a forward");
    refused([&] { first.ForwardBatch(batch, {2, 4}); }, "piece 1 is next", "a step that starts at piece 2");
    refused([&] { first.ForwardBatch(batch, {5, 4}); }, "is not a piece", "a piece past the last");
    std::vector<cyxwiz::Tensor> outputs{first.ForwardBatch(batch, {1, 4})};
    refused([&] { first.ForwardBatch(batch, {3, 4}); }, "piece 2 is next", "a forward that skips a piece");
    refused([&] { first.ForwardBatch(batch, {2, 3}); }, "during a step of 4 pieces", "a piece of a step of 3");
    refused([&] { first.ForwardBatch(rows.batches[1], {2, 4}); }, "another batch", "a piece of the next batch");
    refused([&] { first.ForwardBatch(batch); }, "during a step of 4 pieces", "a whole batch in between");
    refused([&] { first.Backward(gradient, {2, 4}); }, "gradients are added in order, and piece 1 is next", "a backward that skips a piece");
    refused([&] { first.Step(); }, "after the backwards of 0 of the step's 4 pieces", "a step before the backwards");
    for (size_t p = 2; p <= 4; ++p) outputs.push_back(first.ForwardBatch(batch, {p, 4}));
    refused([&] { first.ForwardBatch(batch, {1, 4}); }, "have all run forward", "the next step's piece before this step is over");
    const auto train = [&](size_t p) {
        const cyxwiz::Tensor targets = first.RowsOf(batch.labels, {p, 4});
        cyxwiz::TrainingStepInput step;
        step.targets = &targets;
        step.size = 4;
        return last.LossAndBackward(last.Forward(outputs[p - 1], {p, 4}), step, {p, 4});
    };
    const auto trained = train(1);
    refused([&] { last.Forward(outputs[2], {3, 4}); }, "piece 2 is next", "the last stage, a piece early");
    last.Forward(outputs[1], {2, 4});
    refused([&] { last.Forward(outputs[2], {3, 4}); }, "before the loss and backward of piece 2", "the last stage, the next piece too soon");
    first.Backward(trained.input_gradient, {1, 4});
    refused([&] { first.Backward(trained.input_gradient, {1, 4}); }, "piece 2 is next", "a piece's gradient a second time");
    refused([&] { first.Step(); }, "after the backwards of 1 of the step's 4 pieces", "a step halfway");
    Check(first.InFlight().pieces == 4 && first.InFlight().forwards == 4 && first.InFlight().backwards == 1, "the step is where it was");
    first.Backward(gradient, {2, 4});
    first.Backward(gradient, {3, 4});
    for (const double divisor : {0.0, -1.0, std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity()})
        refused([&] { first.Backward(gradient, {4, 4}, divisor); }, "is not a number above 0", "a divisor of " + std::to_string(divisor));
    // Dropped, the stage trains on as one that had no such step.
    first.DropStepInFlight();
    last.DropStepInFlight();
    StepInPieces(stages, batch, Order::AllForwardFirst);
    Stages untouched = BuildStages(config, {2}, 4);
    StepInPieces(untouched, batch, Order::AllForwardFirst);
    Check(Worst(ParametersOf(stages), ParametersOf(untouched)) <= (af::getActiveBackend() == AF_BACKEND_CPU ? 0.0 : kTolerance),
          "a dropped step leaves nothing behind");
    first.ForwardBatch(batch);
    refused([&] { first.Backward(cyxwiz::Tensor::Ones({kRows, 64}), {}, 2.0); }, "its divisor is 1", "a divisor for one piece");
    Check(first.InFlight().pieces == 0, "a batch in one piece is never a step in flight");
    std::printf("pieces out of turn: refused\n");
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
        if (tokens.is_valid) {
            CheckRefused(tokens, {0, 2}, "reads padded rows' lengths", "layers that read lengths");
            CheckRefused(tokens, {0, tokens.layers.size()}, "reads padded rows' lengths", "the whole model with such layers");
        }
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
        CheckRefused(accumulated, {0, mlp.layers.size()}, "gradient accumulation", "gradient accumulation, the whole model");
        auto excluded = mlp;
        excluded.weight_decay_exclude = "norms_and_biases";
        CheckRefused(excluded, {2, 5}, "weight decay exclusions", "weight decay exclusions");
        CheckRefused(excluded, {0, mlp.layers.size()}, "weight decay exclusions", "weight decay exclusions, the whole model");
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
        // SGD again: Adam divides a gradient by its own size, rounding included
        auto penalised = MlpConfig(gui::NodeType::SGD);  // the penalties once a batch, not once a piece
        penalised.regularization_l1 = 0.001f;
        penalised.regularization_l2 = 0.01f;
        CheckPieces(penalised, "Dense stack, SGD", {{2}, {1, 3}}, 1e-6);
        CheckPieces(mlp, "Dense stack", {{2}, {1, 3}}, 1e-4);
        CheckPieces(ImageConfig(), "image graph", {{1}, {1, 3}}, 1e-4);
        CheckPieces(weighted, "a loss of weight 0.5", {{2}}, 1e-6);
        CheckAgainstTorch();
        CheckRoundingAtTheCut();
        CheckNothingCounts();
        CheckPieceOrder();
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
