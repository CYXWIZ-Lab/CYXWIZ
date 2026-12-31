// Conv1D, the 1-D pools and Batch Norm in graphs that branch (TOFIX251
// 251.20a). Each case is compiled, built and run once on a batch with known
// parameters, and compared with the same layers run by hand: the backend
// modules called one by one on [L, C, N], where a chain runs them, each branch
// on its own with the windows of its own path, the merges done on the host.
// The graph runs its layers on [N, L, C], so the two share no layout. Audio is
// the raw waveform in Whole clip mode (each row its own length); rows are
// table rows of one channel.
//
// Also: what Compile refuses by name and why, a row alone against the same row
// padded in a batch, and padding that holds NaN.
//
// Recurrent layers on a Time Series Window's rows in a graph that branches:
// the edge turns the rows into steps, once for every layer that reads them,
// and the numbers are those of the layers run by hand.
//
// Chains whose 1-D layers form no Conv1D section (a CNN-LSTM, a pool or a Layer
// Norm where a section has none) run the same way: on windows against their
// layers run by hand.
//
// Rows that keep no step after a window: 0 from a recurrent layer and a
// gradient of 0, finite values from an attention, the other rows as alone.
//
// Last, against PyTorch (fixtures/conv1d_paths_pytorch.json,
// generate_conv1d_paths_fixtures.py): eight such models over 20 training steps,
// torch running each row alone, cut to its own length.

#include "audio_graph_test_util.h"

#include "../src/core/code_export.h"
#include "../src/core/data_registry.h"
#include "../src/core/debug_executor.h"
#include "../src/core/global_pool_statistics.h"
#include "../src/core/model_builder.h"
#include "../src/core/spatial_head_module.h"
#include "../src/core/spatial_layer_shapes.h"
#include "../src/gui/loaders/data_loader.h"

#include <cyxwiz/losses/regression.h>
#include <cyxwiz/optimizers/sgd.h>
#include <cyxwiz/sequence_lengths.h>
#include <cyxwiz/sequential.h>

#include <arrow/api.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <exception>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <vector>

using namespace cyxwiz::test::audio_graph;

namespace {

int failures = 0;

void Check(bool condition, const std::string& message) {
    std::printf("  %s %s\n", condition ? "ok  " : "FAIL", message.c_str());
    std::fflush(stdout);
    if (!condition) ++failures;
}

constexpr size_t kBatch = 4, kSteps = 40, kRowWidth = 10, kScoreCount = 2;
const std::vector<int32_t> kLengths = {40, 31, 22, 13};  // each audio row's own samples
constexpr double kTolerance = 1e-4;                      // |built - by hand| / (1 + |by hand|)

// One node of a case: its layer or operation, its settings, its inputs
// ("input" is the model's input).
struct Op {
    std::string name;
    T type;
    Params params;
    std::vector<std::string> inputs;
};

struct Case {
    std::string name;
    bool audio = false;
    std::vector<Op> ops;  // in an order where every input comes first; the last gives the scores
};

Params Conv(int filters, int kernel, const std::string& padding, int stride = 1) {
    return {{"filters", std::to_string(filters)}, {"kernel_size", std::to_string(kernel)},
            {"stride", std::to_string(stride)}, {"padding", padding}};
}

const Params kHalf = {{"pool_size", "2"}, {"stride", "2"}, {"padding", "0"}};

const Params kScoresParams = {{"units", std::to_string(kScoreCount)}};

std::vector<Case> Cases() {
    std::vector<Case> cases;
    for (const bool audio : {true, false}) {
        const std::string kind = audio ? "audio" : "rows";
        cases.push_back({kind + ": linear section", audio,
                         {{"Conv a", T::Conv1D, Conv(4, 3, "valid"), {"input"}},
                          {"Pool a", T::GlobalAvgPool, {}, {"Conv a"}},
                          {"Scores", T::Dense, kScoresParams, {"Pool a"}}}});
        cases.push_back({kind + ": branches after the close", audio,
                         {{"Conv a", T::Conv1D, Conv(4, 3, "valid"), {"input"}},
                          {"Pool a", T::GlobalAvgPool, {}, {"Conv a"}},
                          {"Dense x", T::Dense, {{"units", "3"}}, {"Pool a"}},
                          {"Dense y", T::Dense, {{"units", "3"}}, {"Pool a"}},
                          {"Sum", T::Add, {}, {"Dense x", "Dense y"}},
                          {"Scores", T::Dense, kScoresParams, {"Sum"}}}});
        cases.push_back({kind + ": residual inside the section", audio,
                         {{"Conv a", T::Conv1D, Conv(4, 3, "same"), {"input"}},
                          {"Conv b", T::Conv1D, Conv(4, 3, "same"), {"Conv a"}},
                          {"Sum", T::Add, {}, {"Conv a", "Conv b"}},
                          {"Pool", T::GlobalAvgPool, {}, {"Sum"}},
                          {"Scores", T::Dense, kScoresParams, {"Pool"}}}});
        for (const int a_filters : {1, 4}) {
            cases.push_back({kind + ": parallel branches, a's filters " +
                                 (a_filters == 1 ? std::string("= the input's channels") : "!= the input's channels"),
                             audio,
                             {{"Conv a", T::Conv1D, Conv(a_filters, 3, "valid"), {"input"}},
                              {"Conv b", T::Conv1D, Conv(4, 5, "valid"), {"input"}},
                              {"Pool a", T::GlobalAvgPool, {}, {"Conv a"}},
                              {"Pool b", T::GlobalAvgPool, {}, {"Conv b"}},
                              {"Join", T::Concatenate, {{"dim", "1"}}, {"Pool a", "Pool b"}},
                              {"Scores", T::Dense, kScoresParams, {"Join"}}}});
        }
        // Each path its own windows, a Batch Norm and a 1-D pool on its steps.
        cases.push_back({kind + ": stride, Batch Norm and a pool beside a kernel of 5", audio,
                         {{"Conv a", T::Conv1D, Conv(4, 3, "same", 2), {"input"}},
                          {"Norm a", T::BatchNorm, {}, {"Conv a"}},
                          {"Act a", T::ReLU, {}, {"Norm a"}},
                          {"Half a", T::MaxPool1D, kHalf, {"Act a"}},
                          {"Conv c", T::Conv1D, Conv(3, 3, "same"), {"Half a"}},
                          {"Pool a", T::GlobalAvgPool, {}, {"Conv c"}},
                          {"Conv b", T::Conv1D, Conv(4, 5, "valid"), {"input"}},
                          {"Pool b", T::GlobalAvgPool, {}, {"Conv b"}},
                          {"Join", T::Concatenate, {{"dim", "1"}}, {"Pool a", "Pool b"}},
                          {"Scores", T::Dense, kScoresParams, {"Join"}}}});
    }
    cases.push_back({"rows: a Flatten on each branch", false,
                     {{"Conv a", T::Conv1D, Conv(3, 3, "valid"), {"input"}},
                      {"Flat a", T::Flatten, {}, {"Conv a"}},
                      {"Conv b", T::Conv1D, Conv(4, 3, "same"), {"input"}},
                      {"Half b", T::MaxPool1D, kHalf, {"Conv b"}},
                      {"Flat b", T::Flatten, {}, {"Half b"}},
                      {"Join", T::Concatenate, {{"dim", "1"}}, {"Flat a", "Flat b"}},
                      {"Scores", T::Dense, kScoresParams, {"Join"}}}});
    return cases;
}

// Links the case's nodes after `source` (its output 0 is the model's input)
// and returns the node giving the scores.
int AddOps(Graph& g, const Case& c, int source) {
    std::map<std::string, int> ids;
    for (const auto& op : c.ops) {
        const int id = g.Add(op.type, op.name, op.params);
        for (size_t k = 0; k < op.inputs.size(); ++k)
            g.Link(op.inputs[k] == "input" ? source : ids.at(op.inputs[k]), id, 0, k);
        ids[op.name] = id;
    }
    return ids.at(c.ops.back().name);
}

// Audio: Data Input (the registered whole clips) -> Data Split -> Data Loader
// -> the case -> Cross Entropy -> Adam.
Graph AudioGraphOf(const Case& c) {
    Graph g;
    const int data = g.Add(T::DataInput, "Data Input", {{"file_category", "audio"}, {"dataset_name", "conv1d_branches"},
                                                        {"data_loaded", "true"}, {"configured", "true"}});
    const int split = g.Add(T::DataSplit, "Split", {{"train_ratio", "0.5"}, {"val_ratio", "0.25"}, {"test_ratio", "0.25"}});
    const int loader = g.Add(T::DataLoader, "Loader", {{"batch_size", "4"}, {"epochs", "1"}});
    g.Link(data, split);
    g.Link(split, loader);
    const int scores = AddOps(g, c, loader);
    const int loss = g.Add(T::CrossEntropyLoss, "Loss");
    g.Link(scores, loss);
    g.Link(loader, loss, 1, 1);
    const int adam = g.Add(T::Adam, "Adam");
    g.Link(loss, adam);
    return g;
}

// Rows: a Data Input of kRowWidth values (data and labels pins) -> the case
// -> MSE -> SGD.
Graph RowsGraphOf(const Case& c) {
    Graph g;
    ::gui::MLNode data;
    data.id = g.next_node++;
    data.type = T::DataInput;
    data.name = "Data";
    for (const auto& [type, name] : {std::pair{::gui::PinType::Tensor, "Data"}, std::pair{::gui::PinType::Labels, "Labels"}}) {
        ::gui::NodePin pin;
        pin.id = g.next_pin++;
        pin.type = type;
        pin.name = name;
        pin.is_input = false;
        data.outputs.push_back(pin);
    }
    data.parameters = {{"dataset_name", "conv1d_branch_rows"}, {"shape", "[" + std::to_string(kRowWidth) + "]"}};
    g.nodes.push_back(data);
    const int scores = AddOps(g, c, data.id);
    const int loss = g.Add(T::MSELoss, "Loss");
    g.Link(scores, loss);
    g.Link(data.id, loss, 1, 1);
    const int sgd = g.Add(T::SGD, "SGD", {{"learning_rate", "0.05"}});
    g.Link(loss, sgd);
    return g;
}

std::vector<float> Host(const cyxwiz::Tensor& tensor) {
    const float* data = tensor.ReadData<float>();
    return std::vector<float>(data, data + tensor.NumElements());
}

// Known values for a module's parameters, from its node's name and the key.
void Fill(cyxwiz::Module& module, const std::string& node) {
    auto params = module.GetParameters();
    for (auto& [key, value] : params) {
        double seed = 0.0;
        for (const char ch : node + "/" + key) seed += static_cast<unsigned char>(ch);
        std::vector<float> values(value.NumElements());
        for (size_t i = 0; i < values.size(); ++i)
            values[i] = static_cast<float>(0.3 * std::sin(0.7 * static_cast<double>(i + 1) + 0.013 * seed));
        value = cyxwiz::Tensor(value.Shape(), values.data());
    }
    module.SetParameters(params);
}

// The model's input batch: audio [N, L, 1] with zeros after each row's own
// samples, rows [N, kRowWidth].
cyxwiz::Tensor InputOf(bool audio) {
    const size_t width = audio ? kSteps : kRowWidth;
    std::vector<float> values(kBatch * width, 0.0f);
    for (size_t b = 0; b < kBatch; ++b)
        for (size_t t = 0; t < width; ++t)
            if (!audio || t < static_cast<size_t>(kLengths[b]))
                values[b * width + t] = static_cast<float>(std::sin(0.37 * static_cast<double>(t + 1) + 1.1 * b));
    return audio ? cyxwiz::Tensor({kBatch, kSteps, 1}, values.data()) : cyxwiz::Tensor({kBatch, kRowWidth}, values.data());
}

cyxwiz::Tensor Upstream() {
    std::vector<float> values(kBatch * kScoreCount);
    for (size_t i = 0; i < values.size(); ++i) values[i] = 0.25f * static_cast<float>(std::cos(1.3 * static_cast<double>(i + 1)));
    return cyxwiz::Tensor({kBatch, kScoreCount}, values.data());
}

std::shared_ptr<const cyxwiz::SequenceLengths> Lengths() {
    return std::make_shared<const cyxwiz::SequenceLengths>(
        cyxwiz::Tensor({kBatch}, kLengths.data(), cyxwiz::DataType::Int32), kSteps);
}

// The case's layers run by hand: each module called on its own input, each
// branch with the windows of its own path, the merges on the host.
struct ByHand {
    struct Value {
        cyxwiz::Tensor tensor;
        bool section = false;  // [L,C,N] inside a Conv1D section, else rows
        std::vector<cyxwiz::SequenceWindow> windows;
    };
    std::map<std::string, Value> values;
    std::map<std::string, cyxwiz::Module*> modules;  // the node's module (no layout step)
    std::vector<std::unique_ptr<cyxwiz::Module>> owned;
    std::vector<float> output;

    void Run(const Case& c, const cyxwiz::Tensor& input) {
        const auto lengths = Lengths();
        values["input"] = {input, false, {}};
        for (const auto& op : c.ops) {
            const Value& first = values.at(op.inputs.at(0));
            Value out;
            const auto keep = [&](std::unique_ptr<cyxwiz::Module> module) {
                modules[op.name] = module.get();
                owned.push_back(std::move(module));
                return owned.back().get();
            };
            switch (op.type) {
                case T::Conv1D: {
                    cyxwiz::Tensor x = first.tensor;
                    out.windows = first.windows;
                    if (!first.section) {
                        std::unique_ptr<cyxwiz::Module> layout;
                        if (c.audio) layout = std::make_unique<cyxwiz::SequenceChannelsLastModule>();
                        else layout = std::make_unique<cyxwiz::SequenceRowsModule>(kRowWidth, 1);
                        x = layout->Forward(x);
                        owned.push_back(std::move(layout));
                        out.windows.clear();
                    }
                    const size_t channels = x.Shape().at(1);
                    const auto g = cyxwiz::spatial::ResolveGeometry(T::Conv1D, op.params, channels);
                    auto conv = std::make_unique<cyxwiz::Conv1DModule>(static_cast<int>(channels), g.channels_out,
                                                                       g.kernel, g.stride, g.padding, g.dilation,
                                                                       g.use_bias, g.groups);
                    conv->SetLengthWindows(out.windows);
                    if (c.audio) conv->SetSequenceLengths(lengths);
                    cyxwiz::Module* module = keep(std::move(conv));
                    Fill(*module, op.name);
                    out.tensor = module->Forward(x);
                    out.section = true;
                    out.windows.push_back({static_cast<size_t>(g.kernel), static_cast<size_t>(g.stride),
                                           static_cast<size_t>(g.padding), static_cast<size_t>(g.dilation)});
                    break;
                }
                case T::MaxPool1D: {
                    const auto g = cyxwiz::spatial::ResolveGeometry(op.type, op.params, 0);
                    auto pool = std::make_unique<cyxwiz::MaxPool1DModule>(g.kernel, g.stride, g.padding);
                    pool->SetLengthWindows(first.windows);
                    if (c.audio) pool->SetSequenceLengths(lengths);
                    out = {keep(std::move(pool))->Forward(first.tensor), true, first.windows};
                    out.windows.push_back({static_cast<size_t>(g.kernel), static_cast<size_t>(g.stride),
                                           static_cast<size_t>(g.padding), 1});
                    break;
                }
                case T::BatchNorm: {
                    auto norm = std::make_unique<cyxwiz::SequenceBatchNormModule>(
                        static_cast<int>(first.tensor.Shape().at(1)));
                    norm->SetLengthWindows(first.windows);
                    if (c.audio) norm->SetSequenceLengths(lengths);
                    out = {keep(std::move(norm))->Forward(first.tensor), true, first.windows};
                    break;
                }
                case T::ReLU:
                    out = {keep(std::make_unique<cyxwiz::ReLUModule>())->Forward(first.tensor), true, first.windows};
                    break;
                case T::Flatten:
                    out.tensor = keep(std::make_unique<cyxwiz::SequenceFlattenModule>())->Forward(first.tensor);
                    break;
                case T::GlobalAvgPool: {
                    auto pool = std::make_unique<cyxwiz::SequencePoolModule>(
                        cyxwiz::GlobalPoolStatistic(op.type, op.params), cyxwiz::SequenceTimeAxis::TimeFirst,
                        cyxwiz::kSequencePoolStdEpsilon);
                    pool->SetLengthWindows(first.windows);
                    if (c.audio) pool->SetSequenceLengths(lengths);
                    out.tensor = keep(std::move(pool))->Forward(first.tensor);
                    break;
                }
                case T::Dense: {
                    cyxwiz::Module* module = keep(std::make_unique<cyxwiz::LinearModule>(
                        first.tensor.Shape().at(1), static_cast<size_t>(std::stoi(op.params.at("units"))), true));
                    Fill(*module, op.name);
                    out.tensor = module->Forward(first.tensor);
                    break;
                }
                case T::Add: {
                    const Value& second = values.at(op.inputs.at(1));
                    std::vector<float> sum = Host(first.tensor);
                    const std::vector<float> other = Host(second.tensor);
                    for (size_t i = 0; i < sum.size() && i < other.size(); ++i) sum[i] += other[i];
                    out = {cyxwiz::Tensor(first.tensor.Shape(), sum.data()), first.section,
                           first.windows.size() >= second.windows.size() ? first.windows : second.windows};
                    break;
                }
                case T::Concatenate: {
                    const Value& second = values.at(op.inputs.at(1));
                    const size_t a = first.tensor.Shape().at(1), b = second.tensor.Shape().at(1);
                    const std::vector<float> left = Host(first.tensor), right = Host(second.tensor);
                    std::vector<float> joined;
                    for (size_t n = 0; n < kBatch; ++n) {
                        joined.insert(joined.end(), left.begin() + n * a, left.begin() + (n + 1) * a);
                        joined.insert(joined.end(), right.begin() + n * b, right.begin() + (n + 1) * b);
                    }
                    out.tensor = cyxwiz::Tensor({kBatch, a + b}, joined.data());
                    break;
                }
                default:
                    throw std::runtime_error("no hand run for " + op.name);
            }
            values[op.name] = out;
        }
        output = Host(values.at(c.ops.back().name).tensor);
    }

    // Back from the scores, each node's gradient the sum over its readers.
    void Backward(const Case& c, const cyxwiz::Tensor& upstream) {
        std::map<std::string, std::vector<float>> grads;
        grads[c.ops.back().name] = Host(upstream);
        const auto add_to = [&](const std::string& name, const std::vector<float>& g) {
            if (name == "input") return;
            auto& sum = grads[name];
            if (sum.empty()) sum.assign(g.size(), 0.0f);
            for (size_t i = 0; i < g.size() && i < sum.size(); ++i) sum[i] += g[i];
        };
        for (auto op = c.ops.rbegin(); op != c.ops.rend(); ++op) {
            const auto found = grads.find(op->name);
            if (found == grads.end()) continue;
            const cyxwiz::Tensor grad(values.at(op->name).tensor.Shape(), found->second.data());
            switch (op->type) {
                case T::Conv1D:
                case T::MaxPool1D:
                case T::BatchNorm:
                case T::ReLU:
                case T::Flatten:
                case T::GlobalAvgPool:
                case T::Dense: {
                    const std::vector<float> in = Host(modules.at(op->name)->Backward(grad));
                    // A Conv1D on the model's input has its layout step before it: the input needs no gradient.
                    if (values.at(op->inputs[0]).section || op->type != T::Conv1D) add_to(op->inputs[0], in);
                    break;
                }
                case T::Add:
                    add_to(op->inputs[0], found->second);
                    add_to(op->inputs[1], found->second);
                    break;
                case T::Concatenate: {
                    const size_t a = values.at(op->inputs[0]).tensor.Shape().at(1);
                    const size_t b = values.at(op->inputs[1]).tensor.Shape().at(1);
                    std::vector<float> left, right;
                    for (size_t n = 0; n < kBatch; ++n) {
                        const auto row = found->second.begin() + n * (a + b);
                        left.insert(left.end(), row, row + a);
                        right.insert(right.end(), row + a, row + a + b);
                    }
                    add_to(op->inputs[0], left);
                    add_to(op->inputs[1], right);
                    break;
                }
                default:
                    break;
            }
        }
    }
};

std::string ShapeText(const std::vector<size_t>& shape) {
    std::string text;
    for (size_t d : shape) text += (text.empty() ? "" : ", ") + std::to_string(d);
    return "[" + text + "]";
}

double Worst(const std::vector<float>& built, const std::vector<float>& by_hand) {
    if (built.size() != by_hand.size()) return INFINITY;
    double worst = 0.0;
    for (size_t i = 0; i < built.size(); ++i) {
        const double apart = std::fabs(static_cast<double>(built[i]) - by_hand[i]) / (1.0 + std::fabs(by_hand[i]));
        if (!std::isfinite(apart)) return INFINITY;  // std::max would drop a NaN
        worst = std::max(worst, apart);
    }
    return worst;
}

// The built model's modules with parameters, by node name.
std::map<std::string, cyxwiz::Module*> ModulesByNode(cyxwiz::BuiltExecutableModel& built) {
    std::map<std::string, cyxwiz::Module*> by_node;
    for (const auto& p : built.module_provenance) {
        if (!p.created()) continue;
        cyxwiz::Module* module = built.model->LayerModule(*p.module_index);
        if (module && module->HasParameters()) by_node[p.node_name] = module;
    }
    return by_node;
}

struct Facts {
    std::string outcome;
    bool right = false;
};

Facts Probe(const Case& c) {
    Facts facts;
    const Graph graph = c.audio ? AudioGraphOf(c) : RowsGraphOf(c);
    // Rows name no loaded dataset: the Data Input's shape gives them.
    const auto config = cyxwiz::GraphCompiler{}.Compile(graph.nodes, graph.links, !c.audio);
    if (!config.is_valid) {
        for (const auto& issue : config.issues)
            if (issue.level == cyxwiz::IssueLevel::Error) {
                facts.outcome = "refused at Compile on '" + issue.node_name + "': " + issue.message;
                break;
            }
        return facts;
    }
    ByHand hand;
    const cyxwiz::Tensor input = InputOf(c.audio);
    try {
        hand.Run(c, input);
        hand.Backward(c, Upstream());
    } catch (const std::exception& e) {
        facts.outcome = std::string("the hand run throws (a test fault): ") + e.what();
        return facts;
    }

    cyxwiz::BuiltExecutableModel built;
    try {
        built = cyxwiz::BuildExecutableFromConfig(config);
    } catch (const std::exception& e) {
        facts.outcome = std::string("error at build (throws): ") + e.what();
        return facts;
    }
    if (!built.ok()) {
        facts.outcome = "error at build: " + built.error_message;
        return facts;
    }
    cyxwiz::IExecutableModel& model = *built.model;
    const auto by_node = ModulesByNode(built);
    std::string mismatch;
    for (const auto& [name, mine] : hand.modules) {
        if (!mine->HasParameters()) continue;
        const auto found = by_node.find(name);
        if (found == by_node.end()) {
            mismatch += " '" + name + "' has no module in the built model;";
            continue;
        }
        const auto theirs = found->second->GetParameters();
        const auto params = mine->GetParameters();
        bool same = theirs.size() == params.size();
        for (const auto& [key, value] : params) {
            const auto other = theirs.find(key);
            if (other == theirs.end() || other->second.Shape() != value.Shape()) {
                same = false;
                mismatch += " '" + name + "' " + key + " is " +
                            (other == theirs.end() ? std::string("missing") : ShapeText(other->second.Shape())) +
                            " built, " + ShapeText(value.Shape()) + " from its input;";
            }
        }
        if (same) found->second->SetParameters(params);
    }
    const auto run = [&] {
        model.SetTraining(true);
        if (c.audio) model.SetSequenceLengths(Lengths());
        std::vector<float> output = Host(model.Forward(input));
        model.Backward(Upstream());
        return output;
    };
    if (!mismatch.empty()) {
        // Its own parameters, then: does the run stop or go on?
        facts.outcome = "WRONG build:" + mismatch;
        try {
            (void)run();
            facts.outcome += " and the run gives no error";
        } catch (const std::exception& e) {
            facts.outcome += std::string(" and the run throws: ") + e.what();
        }
        return facts;
    }
    try {
        const std::vector<float> output = run();
        const double out = Worst(output, hand.output);
        double grad = 0.0;
        std::string worst_grad;
        for (const auto& [name, mine] : hand.modules) {
            if (!mine->HasParameters()) continue;
            const auto theirs = by_node.at(name)->GetGradients();
            for (const auto& [key, value] : mine->GetGradients()) {
                const auto other = theirs.find(key);
                const double d = other == theirs.end() ? INFINITY : Worst(Host(other->second), Host(value));
                if (d > grad) {
                    grad = d;
                    worst_grad = name + " " + key;
                }
            }
        }
        char text[200];
        std::snprintf(text, sizeof(text), "output %.2e, gradients %.2e%s", out, grad,
                      worst_grad.empty() ? "" : (" (worst " + worst_grad + ")").c_str());
        facts.right = out <= kTolerance && grad <= kTolerance;
        facts.outcome = (facts.right ? "right: " : "WRONG numbers: ") + std::string(text);
    } catch (const std::exception& e) {
        facts.outcome = std::string("error at run: ") + e.what();
    }
    return facts;
}

cyxwiz::TrainingConfiguration CompileCase(bool audio, const std::vector<Op>& ops, const std::string& shape = "") {
    const Case c{"", audio, ops};
    Graph graph = audio ? AudioGraphOf(c) : RowsGraphOf(c);
    if (!shape.empty()) graph.nodes.front().parameters["shape"] = shape;
    return cyxwiz::GraphCompiler{}.Compile(graph.nodes, graph.links, !audio);
}

// What Compile refuses in a graph that branches, by its words and its node.
void CheckRefusals() {
    const auto defaults = CompileCase(false, {{"Tokens", T::Embedding, {{"num_embeddings", "15"}}, {"input"}},
                                              {"Pool", T::GlobalAvgPool, {}, {"Tokens"}},
                                              {"Scores", T::Dense, kScoresParams, {"Pool"}}}, "[7]");
    Check(defaults.is_valid && !defaults.layers.empty() &&
              defaults.layers.front().output_shape == std::vector<size_t>{7, 256},
          "an absent embedding width uses the editor and builder default" + ErrorsOf(defaults));
    const Op pool{"Pool", T::GlobalAvgPool, {}, {"Sum"}}, scores{"Scores", T::Dense, kScoresParams, {"Pool"}};
    const Op sum{"Sum", T::Add, {}, {"Conv a", "Half b"}};
    const Op half{"Half b", T::MaxPool1D, kHalf, {"input"}};
    // A second path that is always right, so the graph branches.
    const std::vector<Op> beside = {{"Conv z", T::Conv1D, Conv(4, 3, "same"), {"input"}},
                                    {"Pool z", T::GlobalAvgPool, {}, {"Conv z"}}};
    const auto with_beside = [&](std::vector<Op> ops, const std::string& last) {
        ops.insert(ops.end(), beside.begin(), beside.end());
        ops.push_back({"Join", T::Concatenate, {{"dim", "1"}}, {last, "Pool z"}});
        ops.push_back({"Scores", T::Dense, kScoresParams, {"Join"}});
        return ops;
    };
    const auto refused = [](const cyxwiz::TrainingConfiguration& config, const std::string& node, const std::string& words) {
        const bool found = std::any_of(config.issues.begin(), config.issues.end(), [&](const auto& issue) {
            return issue.level == cyxwiz::IssueLevel::Error && issue.node_name == node && Has(issue.message, words);
        });
        Check(!config.is_valid && found, "refused on '" + node + "': " + words + " (" + ErrorsOf(config) + ")");
    };
    const auto builds = [](const cyxwiz::TrainingConfiguration& config, const std::string& what) {
        const auto built = config.is_valid ? cyxwiz::BuildExecutableFromConfig(config) : cyxwiz::BuiltExecutableModel{};
        Check(config.is_valid && built.ok(), what + " (" + ErrorsOf(config) + built.error_message + ")");
    };

    // Kernel 3, stride 2, padding 1 beside a pool of 2: 20 and 20 steps of
    // the longest clip's 40, and 20 and 19 of 39.
    const std::vector<Op> strided = {{"Conv a", T::Conv1D, Conv(1, 3, "same", 2), {"input"}}, half, sum, pool, scores};
    refused(CompileCase(true, strided), "Sum",
            "adds sequences whose steps differ: 'Conv a' keeps 20 of 39 steps and 'Half b' keeps 19");
    builds(CompileCase(false, strided), "the same merge compiles for rows of one length");
    refused(CompileCase(false, {{"Conv a", T::Conv1D, Conv(4, 3, "valid"), {"input"}},
                                {"Half b", T::Conv1D, Conv(4, 3, "same"), {"input"}}, sum, pool, scores}),
            "Sum", "'Conv a' keeps 8 of 10 steps and 'Half b' keeps 10");

    refused(CompileCase(false, with_beside({{"Conv a", T::Conv1D, Conv(4, 3, "same"), {"input"}},
                                            {"Pool a", T::GlobalAvgPool, {}, {"Conv a"}},
                                            {"Late", T::Conv1D, Conv(4, 3, "same"), {"Pool a"}},
                                            {"Pool l", T::GlobalAvgPool, {}, {"Late"}}},
                                           "Pool l")),
            "Late", "needs a sequence [steps, features] and gets [4]");
    refused(CompileCase(false, with_beside({{"Conv a", T::Conv1D, Conv(4, 4, "same"), {"input"}},
                                            {"Pool a", T::GlobalAvgPool, {}, {"Conv a"}}},
                                           "Pool a")),
            "Conv a", "padding 'same' needs an odd kernel size");
    refused(CompileCase(false, with_beside({{"Conv a", T::Conv1D, Conv(4, 3, "same"), {"input"}},
                                            {"Dense a", T::Dense, {{"units", "3"}}, {"Conv a"}}},
                                           "Dense a")),
            "Dense a", "use Time Distributed, a Dense on every step, or end them with a Flatten, a Global Avg / Max Pool or an Attentive Pool");
    refused(CompileCase(false, {{"Conv a", T::Conv1D, Conv(4, 3, "same"), {"input"}},
                                {"Flat a", T::Flatten, {}, {"Conv a"}},
                                {"Flat b", T::Flatten, {}, {"input"}},
                                {"Join", T::Concatenate, {{"dim", "1"}}, {"Flat a", "Flat b"}},
                                {"Scores", T::Dense, kScoresParams, {"Join"}}},
                        "[8, 8, 1]"),
            "Conv a", "reads sequences and gets an image [8, 8, 1]: use Conv2D");

    // Whole clips: a Flatten's width, and a window longer than the shortest
    // clip (13 samples) on one path only. A recurrent layer reads a stride's steps.
    refused(CompileCase(true, with_beside({{"Conv a", T::Conv1D, Conv(4, 3, "same", 2), {"input"}},
                                           {"Flat a", T::Flatten, {}, {"Conv a"}}},
                                          "Flat a")),
            "Flat a", "needs every clip to have the same number of samples");
    const auto recurrent = [&](int stride) {
        return with_beside({{"Conv a", T::Conv1D, Conv(4, 3, "same", stride), {"input"}},
                            {"Reader", T::LSTM, {{"hidden_size", "4"}}, {"Conv a"}}},
                           "Reader");
    };
    builds(CompileCase(true, recurrent(2)), "an LSTM after a stride on whole clips");
    builds(CompileCase(true, recurrent(1)), "an LSTM after a Conv1D that keeps every step");
    builds(CompileCase(false, recurrent(2)), "an LSTM after a stride on rows of one length");
    refused(CompileCase(true, with_beside({{"Conv a", T::Conv1D, Conv(4, 14, "valid"), {"input"}},
                                           {"Pool a", T::GlobalAvgPool, {}, {"Conv a"}}},
                                          "Pool a")),
            "Conv a", "each clip keeps its own samples through the layers before it, so 'Conv a' gets 13 steps");

    const Case graph{"", false, strided};
    const Graph rows = RowsGraphOf(graph);
    const auto exports = [](const Graph& g, const char* window) {
        const std::string code = cyxwiz::ExportGraphCode(g.nodes, g.links, cyxwiz::CodeFramework::PyTorch).code;
        return Has(code, "class GeneratedModel") && Has(code, window) &&
               Has(code, "(x.transpose(1, 2)).transpose(1, 2)  # over [batch, channels, steps]");
    };
    Check(exports(rows, "stride=2"), "the PyTorch export writes it");
    const Graph chain = RowsGraphOf({"", false,
                                     {{"Conv a", T::Conv1D, Conv(4, 3, "same"), {"input"}},
                                      {"Reader", T::LSTM, {{"hidden_size", "4"}}, {"Conv a"}},
                                      {"Scores", T::Dense, kScoresParams, {"Reader"}}}});
    Check(exports(chain, "kernel_size=3"), "and a chain that forms no Conv1D section");
}

// The padding never reaches a result: the shortest clip alone gives the scores
// and the gradients it gives padded to 40 samples, and NaN in the padding
// changes no bit of them.
void CheckPadding() {
    for (const Case& c : Cases()) {
        // Batch Norm's statistics are the batch's, so a row alone differs there.
        if (!c.audio || std::any_of(c.ops.begin(), c.ops.end(), [](const Op& op) { return op.type == T::BatchNorm; }))
            continue;
        const auto config = CompileCase(true, c.ops);
        auto built = config.is_valid ? cyxwiz::BuildExecutableFromConfig(config) : cyxwiz::BuiltExecutableModel{};
        Check(built.ok(), c.name + ": builds (" + ErrorsOf(config) + built.error_message + ")");
        if (!built.ok()) continue;
        const auto modules = ModulesByNode(built);
        for (const auto& [name, module] : modules) Fill(*module, name);
        const int32_t own = kLengths.back();
        const auto run = [&](size_t steps, float padding) {
            std::vector<float> values(steps, padding);
            for (int32_t t = 0; t < own; ++t) values[static_cast<size_t>(t)] = static_cast<float>(std::sin(0.37 * (t + 1)));
            const float up[kScoreCount] = {0.5f, -0.25f};
            built.model->SetTraining(true);
            built.model->SetSequenceLengths(std::make_shared<const cyxwiz::SequenceLengths>(
                cyxwiz::Tensor({1}, &own, cyxwiz::DataType::Int32), steps));
            std::vector<float> all = Host(built.model->Forward(cyxwiz::Tensor({1, steps, 1}, values.data())));
            (void)built.model->Backward(cyxwiz::Tensor({1, kScoreCount}, up));
            for (const auto& [name, module] : modules)
                for (const auto& [key, gradient] : module->GetGradients()) {
                    const std::vector<float> g = Host(gradient);
                    all.insert(all.end(), g.begin(), g.end());
                }
            return all;
        };
        const auto padded = run(kSteps, 0.0f);
        const double apart = Worst(run(static_cast<size_t>(own), 0.0f), padded);
        Check(apart <= 1e-5, c.name + ": a row alone gives what it gives padded (" + std::to_string(apart) + ")");
        Check(run(kSteps, std::numeric_limits<float>::quiet_NaN()) == padded,
              c.name + ": NaN in the padding changes no bit");
    }
}

// A graph's Flatten writes 0 after each row's own steps, whatever is there (a
// Sigmoid makes 0.5 of a Conv1D's 0), and passes no gradient back to them.
void CheckFlattenPadding() {
    constexpr size_t kRows = 2, kLong = 4, kChannels = 3;
    const std::vector<int32_t> own = {4, 1};
    std::vector<float> steps(kRows * kLong * kChannels), up(steps.size()), flat(steps.size(), 0.0f), back(steps.size(), 0.0f);
    for (size_t i = 0; i < steps.size(); ++i) {
        steps[i] = static_cast<float>(i + 1);
        up[i] = static_cast<float>(100 + i);
    }
    for (size_t b = 0; b < kRows; ++b)
        for (size_t t = 0; t < static_cast<size_t>(own[b]); ++t)
            for (size_t c = 0; c < kChannels; ++c) {
                const size_t step = (b * kLong + t) * kChannels + c, column = (b * kChannels + c) * kLong + t;
                flat[column] = steps[step];
                back[step] = up[column];
            }
    cyxwiz::SequenceStepsFlattenModule flatten;
    flatten.SetSequenceLengths(std::make_shared<const cyxwiz::SequenceLengths>(
        cyxwiz::Tensor({kRows}, own.data(), cyxwiz::DataType::Int32), kLong));
    Check(Host(flatten.Forward(cyxwiz::Tensor({kRows, kLong, kChannels}, steps.data()))) == flat,
          "a Flatten on steps writes 0 after each row's own");
    Check(Host(flatten.Backward(cyxwiz::Tensor({kRows, kLong * kChannels}, up.data()))) == back,
          "and passes them no gradient");
}

constexpr size_t kWindow = 6, kHidden = 4;

// Data Input (a series of `channels` columns) -> Time Series Window (kWindow
// steps) -> Data Loader -> `ops` -> MSE -> Adam.
Graph WindowsGraphOf(const std::vector<Op>& ops, size_t channels) {
    Graph g;
    const int data = g.Add(T::DataInput, "Series", {{"file_category", "timeseries"}, {"dataset_name", "branch_series"},
                                                    {"label_column", ""}});
    const int window = g.Add(T::TimeSeriesWindow, "Window",
                             {{"value_col", "value"}, {"feature_cols", channels == 2 ? "other" : ""},
                              {"input_width", std::to_string(kWindow)}, {"label_width", "1"}});
    const int loader = g.Add(T::DataLoader, "Loader");
    g.Link(data, window);
    g.Link(window, loader);
    const int scores = AddOps(g, {"windows", false, ops}, loader);
    const int loss = g.Add(T::MSELoss, "Loss");
    g.Link(scores, loss);
    g.Link(loader, loss, 1, 1);
    const int adam = g.Add(T::Adam, "Adam");
    g.Link(loss, adam);
    return g;
}

cyxwiz::TrainingConfiguration CompileWindows(const std::vector<Op>& ops, size_t channels = 1) {
    const Graph g = WindowsGraphOf(ops, channels);
    return cyxwiz::GraphCompiler{}.Compile(g.nodes, g.links, true);
}

std::unique_ptr<cyxwiz::Module> Recurrent(T type, size_t channels) {
    if (type == T::LSTM) return std::make_unique<cyxwiz::LSTMModule>(channels, kHidden, 1, false, false);
    if (type == T::GRU) return std::make_unique<cyxwiz::GRUModule>(channels, kHidden, 1, false, false);
    return std::make_unique<cyxwiz::RNNModule>(channels, kHidden, 1, false, "tanh", false);
}

// Two recurrent layers and a Dense on the same windows, the second one through
// an Identity, added together: the output, every gradient and the windows' own
// gradient against the layers run by hand, the recurrent ones on the windows
// turned into [N, steps, channels] value by value.
void CheckWindowsByHand(T first, T second, size_t channels) {
    const std::string name = std::to_string(channels) + " channel(s), readers " +
                             std::to_string(static_cast<int>(first)) + " and " + std::to_string(static_cast<int>(second));
    const Params hidden = {{"hidden_size", std::to_string(kHidden)}, {"return_sequences", "false"}};
    const Params dense = {{"units", std::to_string(kHidden)}};
    const auto config = CompileWindows({{"Reader a", first, hidden, {"input"}},
                                        {"Pass", T::Identity, {}, {"input"}},
                                        {"Reader b", second, hidden, {"Pass"}},
                                        {"Rows", T::Dense, dense, {"input"}},
                                        {"Sum a", T::Add, {}, {"Reader a", "Rows"}},
                                        {"Sum b", T::Add, {}, {"Sum a", "Reader b"}},
                                        {"Out", T::Dense, {{"units", "1"}}, {"Sum b"}}},
                                       channels);
    Check(config.is_valid, name + ": compiles" + ErrorsOf(config));
    if (!config.is_valid) return;
    auto built = cyxwiz::BuildExecutableFromConfig(config);
    Check(built.ok(), name + ": builds: " + built.error_message);
    if (!built.ok()) return;

    const size_t width = kWindow * channels;
    std::vector<float> rows(kBatch * width), steps(rows.size());
    for (size_t i = 0; i < rows.size(); ++i) rows[i] = static_cast<float>(0.8 * std::sin(0.41 * static_cast<double>(i + 1)));
    // One value of the windows: channel after channel in a row, step after step in a sequence.
    const auto in_row = [&](size_t n, size_t t, size_t c) { return n * width + c * kWindow + t; };
    const auto in_steps = [&](size_t n, size_t t, size_t c) { return (n * kWindow + t) * channels + c; };
    for (size_t n = 0; n < kBatch; ++n)
        for (size_t t = 0; t < kWindow; ++t)
            for (size_t c = 0; c < channels; ++c) steps[in_steps(n, t, c)] = rows[in_row(n, t, c)];
    const cyxwiz::Tensor row_input({kBatch, width}, rows.data());
    const cyxwiz::Tensor step_input({kBatch, kWindow, channels}, steps.data());

    std::map<std::string, std::unique_ptr<cyxwiz::Module>> hand;
    hand["Reader a"] = Recurrent(first, channels);
    hand["Reader b"] = Recurrent(second, channels);
    hand["Rows"] = std::make_unique<cyxwiz::LinearModule>(width, kHidden, true);
    hand["Out"] = std::make_unique<cyxwiz::LinearModule>(kHidden, 1, true);
    auto by_node = ModulesByNode(built);
    for (auto& [node, module] : hand) {
        Fill(*module, node);
        const auto found = by_node.find(node);
        Check(found != by_node.end(), name + ": '" + node + "' has a module");
        if (found == by_node.end()) return;
        found->second->SetParameters(module->GetParameters());
    }
    std::vector<float> sum = Host(hand["Reader a"]->Forward(step_input));
    for (const auto& part : {Host(hand["Reader b"]->Forward(step_input)), Host(hand["Rows"]->Forward(row_input))})
        for (size_t i = 0; i < sum.size(); ++i) sum[i] += part.at(i);
    const std::vector<float> expected = Host(hand["Out"]->Forward(cyxwiz::Tensor({kBatch, kHidden}, sum.data())));
    std::vector<float> up(kBatch);
    for (size_t n = 0; n < kBatch; ++n) up[n] = 0.5f - 0.3f * static_cast<float>(n);
    const cyxwiz::Tensor upstream({kBatch, 1}, up.data());
    const cyxwiz::Tensor into_sum = hand["Out"]->Backward(upstream);
    std::vector<float> input_grad = Host(hand["Rows"]->Backward(into_sum));
    for (const char* reader : {"Reader a", "Reader b"}) {
        const std::vector<float> grad = Host(hand[reader]->Backward(into_sum));
        for (size_t n = 0; n < kBatch; ++n)
            for (size_t t = 0; t < kWindow; ++t)
                for (size_t c = 0; c < channels; ++c) input_grad[in_row(n, t, c)] += grad.at(in_steps(n, t, c));
    }

    built.model->SetTraining(true);
    // Twice: the second forward must not read the first one's turned windows.
    (void)built.model->Forward(cyxwiz::Tensor::Zeros({kBatch, width}));
    const double output = Worst(Host(built.model->Forward(row_input)), expected);
    const cyxwiz::Tensor windows_grad = built.model->Backward(upstream);
    Check(output <= kTolerance, name + ": the output of the layers run by hand (" + std::to_string(output) + ")");
    Check(windows_grad.Shape() == std::vector<size_t>({kBatch, width}) &&
              Worst(Host(windows_grad), input_grad) <= kTolerance,
          name + ": the windows' gradient is the three readers' together, in the rows' order");
    double worst = 0.0;
    for (auto& [node, module] : hand) {
        const auto theirs = by_node.at(node)->GetGradients();
        for (const auto& [key, value] : module->GetGradients()) {
            const auto other = theirs.find(key);
            worst = std::max(worst, other == theirs.end() ? INFINITY : Worst(Host(other->second), Host(value)));
        }
    }
    Check(worst <= kTolerance, name + ": every parameter's gradient (" + std::to_string(worst) + ")");
}

// A chain of windows (two channels) that forms no Conv1D section: the output,
// every gradient and the windows' own gradient against `layers` run one after
// another on the windows turned into [N, steps, channels] value by value.
void CheckChainByHand(const std::string& name, const std::vector<Op>& ops,
                      std::vector<std::unique_ptr<cyxwiz::Module>> layers) {
    constexpr size_t kChannels = 2, kWidth = kWindow * kChannels;
    const auto config = CompileWindows(ops, kChannels);
    Check(config.is_valid, name + ": compiles " + ErrorsOf(config));
    if (!config.is_valid) return;
    auto built = cyxwiz::BuildExecutableFromConfig(config);
    Check(built.ok(), name + ": builds " + built.error_message);
    if (!built.ok()) return;
    std::vector<float> rows(kBatch * kWidth), steps(rows.size());
    const auto turned = [](size_t i) {  // a row's value, in [N, steps, channels]
        const size_t n = i / kWidth, c = i % kWidth / kWindow, t = i % kWindow;
        return (n * kWindow + t) * kChannels + c;
    };
    for (size_t i = 0; i < rows.size(); ++i)
        steps[turned(i)] = rows[i] = static_cast<float>(0.8 * std::sin(0.41 * static_cast<double>(i + 1)));

    const auto by_node = ModulesByNode(built);
    cyxwiz::Tensor x({kBatch, kWindow, kChannels}, steps.data());
    for (size_t i = 0; i < layers.size(); ++i) {
        layers[i]->SetTraining(true);
        if (layers[i]->HasParameters()) {
            Fill(*layers[i], ops[i].name);
            by_node.at(ops[i].name)->SetParameters(layers[i]->GetParameters());
        }
        x = layers[i]->Forward(x);
    }
    std::vector<float> up(kBatch);
    for (size_t n = 0; n < kBatch; ++n) up[n] = 0.5f - 0.3f * static_cast<float>(n);
    const cyxwiz::Tensor upstream({kBatch, 1}, up.data());
    cyxwiz::Tensor gradient = upstream;
    for (auto layer = layers.rbegin(); layer != layers.rend(); ++layer) gradient = (*layer)->Backward(gradient);
    const std::vector<float> by_steps = Host(gradient);
    std::vector<float> by_rows(rows.size());
    for (size_t i = 0; i < rows.size(); ++i) by_rows[i] = by_steps.at(turned(i));

    built.model->SetTraining(true);
    const double output = Worst(Host(built.model->Forward(cyxwiz::Tensor({kBatch, kWidth}, rows.data()))), Host(x));
    const cyxwiz::Tensor windows_gradient = built.model->Backward(upstream);
    double worst = Worst(Host(windows_gradient), by_rows);
    for (size_t i = 0; i < layers.size(); ++i) {
        if (!layers[i]->HasParameters()) continue;
        const auto theirs = by_node.at(ops[i].name)->GetGradients();
        for (const auto& [key, value] : layers[i]->GetGradients()) {
            const auto other = theirs.find(key);
            worst = std::max(worst, other == theirs.end() ? INFINITY : Worst(Host(other->second), Host(value)));
        }
    }
    Check(output <= kTolerance && worst <= kTolerance,
          name + ": its layers run by hand (output " + std::to_string(output) + ", gradients " + std::to_string(worst) + ")");
    const auto debugged = cyxwiz::DebugExecutor(config).Run();
    Check(debugged.success && debugged.loss_finite, name + ": Local Debug runs it " + debugged.failure_summary);
}

void CheckChainsOnWindows() {
    const auto steps_first = cyxwiz::SequenceTimeAxis::BatchFirst;
    const Params hidden = {{"hidden_size", std::to_string(kHidden)}, {"return_sequences", "false"}};
    const auto last = [&](std::vector<std::unique_ptr<cyxwiz::Module>>& layers) {
        layers.push_back(std::make_unique<cyxwiz::LinearModule>(kHidden, 1, true));
        return std::move(layers);
    };
    const auto conv = [&](int in, int kernel, int padding) {
        return std::make_unique<cyxwiz::Conv1DModule>(in, 4, kernel, 1, padding, 1, true, 1, steps_first);
    };
    {
        std::vector<std::unique_ptr<cyxwiz::Module>> layers;
        layers.push_back(conv(2, 3, 0));
        layers.push_back(std::make_unique<cyxwiz::ReLUModule>());
        layers.push_back(Recurrent(T::LSTM, 4));
        CheckChainByHand("Conv1D -> ReLU -> LSTM on windows",
                         {{"Conv", T::Conv1D, Conv(4, 3, "valid"), {"input"}},
                          {"Act", T::ReLU, {}, {"Conv"}},
                          {"Reader", T::LSTM, hidden, {"Act"}},
                          {"Out", T::Dense, {{"units", "1"}}, {"Reader"}}},
                         last(layers));
    }
    {
        std::vector<std::unique_ptr<cyxwiz::Module>> layers;
        layers.push_back(std::make_unique<cyxwiz::MaxPool1DModule>(2, 2, 0, steps_first));
        layers.push_back(conv(2, 3, 1));
        layers.push_back(std::make_unique<cyxwiz::LayerNormModule>(std::vector<int>{4}));
        layers.push_back(Recurrent(T::GRU, 4));
        CheckChainByHand("Max Pool 1D -> Conv1D -> Layer Norm -> GRU on windows",
                         {{"Half", T::MaxPool1D, kHalf, {"input"}},
                          {"Conv", T::Conv1D, Conv(4, 3, "same"), {"Half"}},
                          {"Norm", T::LayerNorm, {}, {"Conv"}},
                          {"Reader", T::GRU, hidden, {"Norm"}},
                          {"Out", T::Dense, {{"units", "1"}}, {"Reader"}}},
                         last(layers));
    }
}

// Two rows of 6 and 3 steps through a window of 5: 2 steps left and none. The
// layer reads the 2 steps the batch has, the second row's past its end (7s,
// which nothing may read). Its first row must give what it gives alone.
void CheckRowsWithNoStep() {
    static constexpr size_t kWidth = 4, kLeft = 2;
    const int32_t lengths[] = {6, 3};
    const auto given = std::make_shared<const cyxwiz::SequenceLengths>(
        cyxwiz::Tensor({2}, lengths, cyxwiz::DataType::Int32), 6);
    std::vector<float> both(2 * kLeft * kWidth, 7.0f);
    for (size_t i = 0; i < kLeft * kWidth; ++i) both[i] = static_cast<float>(std::cos(0.9 * static_cast<double>(i + 1)));
    const auto check = [&](const std::string& name, const std::function<std::unique_ptr<cyxwiz::Module>()>& make,
                           bool attention) {
        const auto padded = make(), alone = make();
        Fill(*padded, name);
        alone->SetParameters(padded->GetParameters());
        padded->SetTraining(true);
        alone->SetTraining(true);
        auto* reader = dynamic_cast<cyxwiz::WindowedSequenceLengthReader*>(padded.get());
        Check(reader != nullptr, name + " reads lengths through windows");
        if (!reader) return;
        reader->SetLengthWindows({cyxwiz::SequenceWindow{5, 1, 0, 1}});
        reader->SetSequenceLengths(given);
        const cyxwiz::Tensor out = padded->Forward(cyxwiz::Tensor({2, kLeft, kWidth}, both.data()));
        const cyxwiz::Tensor out_alone = alone->Forward(cyxwiz::Tensor({1, kLeft, kWidth}, both.data()));
        const std::vector<float> values = Host(out), first = Host(out_alone);
        const auto finite = [](const std::vector<float>& v) {
            return std::all_of(v.begin(), v.end(), [](float x) { return std::isfinite(x); });
        };
        const auto zero = [](const std::vector<float>& v) {
            return std::all_of(v.begin(), v.end(), [](float x) { return x == 0.0f; });
        };
        const auto half = [](const std::vector<float>& v, bool second) {
            const auto middle = v.begin() + static_cast<std::ptrdiff_t>(v.size() / 2);
            return second ? std::vector<float>(middle, v.end()) : std::vector<float>(v.begin(), middle);
        };
        Check(Worst(half(values, false), first) <= 1e-5, name + ": the row with steps gives what it gives alone");
        Check(attention ? finite(half(values, true)) : zero(half(values, true)),
              name + ": the row with no step gives " + (attention ? "finite values" : "0"));

        // What follows an attention reads none of that row's steps, so gives it no gradient.
        std::vector<float> up(values.size());
        for (size_t i = 0; i < up.size(); ++i)
            up[i] = attention && i >= up.size() / 2 ? 0.0f : 0.3f - 0.1f * static_cast<float>(i % 5);
        const std::vector<float> back = Host(padded->Backward(cyxwiz::Tensor(out.Shape(), up.data())));
        const std::vector<float> back_alone = Host(alone->Backward(cyxwiz::Tensor(out_alone.Shape(), up.data())));
        double worst = Worst(half(back, false), back_alone);
        const auto theirs = padded->GetGradients();
        for (const auto& [key, value] : alone->GetGradients()) worst = std::max(worst, Worst(Host(theirs.at(key)), Host(value)));
        Check(zero(half(back, true)), name + ": the row with no step gets a gradient of 0");
        Check(worst <= 1e-5, name + ": every other gradient is the first row's alone (" + std::to_string(worst) + ")");
    };
    for (const bool steps : {false, true})
        for (const bool both_ways : {false, true}) {
            const std::string kind = std::string(both_ways ? " in both directions" : "") + (steps ? ", every step" : ", last step");
            check("LSTM" + kind, [=] { return std::make_unique<cyxwiz::LSTMModule>(kWidth, 3, 1, both_ways, steps); }, false);
            check("GRU" + kind, [=] { return std::make_unique<cyxwiz::GRUModule>(kWidth, 3, 1, both_ways, steps); }, false);
            check("RNN" + kind, [=] { return std::make_unique<cyxwiz::RNNModule>(kWidth, 3, 1, steps, "tanh", both_ways); }, false);
        }
    check("Multi-Head Attention", [] { return std::make_unique<cyxwiz::MultiHeadAttentionModule>(kWidth, 2); }, true);
    check("Linear Attention", [] { return std::make_unique<cyxwiz::LinearAttentionModule>(kWidth, 2); }, true);
    check("Transformer Encoder", [] { return std::make_unique<cyxwiz::TransformerEncoderModule>(kWidth, 2, 8, 0.0f); }, true);
}

void CheckRecurrentOnWindows() {
    arrow::FloatBuilder first, second;
    for (int row = 0; row < 48; ++row) {
        (void)first.Append(static_cast<float>(std::sin(0.3 * row)));
        (void)second.Append(static_cast<float>(std::cos(0.2 * row)));
    }
    std::shared_ptr<arrow::Array> values, others;
    Check(first.Finish(&values).ok() && second.Finish(&others).ok(), "the series is made");
    cyxwiz::DataRegistry::Instance().RegisterArrowTable(
        arrow::Table::Make(arrow::schema({arrow::field("value", arrow::float32()), arrow::field("other", arrow::float32())}),
                           {values, others}),
        "branch_series");
    const Params hidden = {{"hidden_size", "4"}}, one = {{"units", "1"}}, three = {{"units", "3"}};
    auto oversized = WindowsGraphOf({{"Out", T::Dense, one, {"input"}}}, 2);
    for (auto& node : oversized.nodes)
        if (node.type == T::TimeSeriesWindow) node.parameters["input_width"] = "1073741824";
    const auto rejected = cyxwiz::GraphCompiler{}.Compile(oversized.nodes, oversized.links, true);
    Check(!rejected.is_valid && ErrorsOf(rejected).find("column count") != std::string::npos,
          "a two-channel window that overflows the column count is refused");
    for (const T type : {T::LSTM, T::GRU, T::RNN}) {
        for (const auto& [key, value] : Params{{"hidden_size", "-2"}, {"num_layers", "2x"}}) {
            const auto invalid = CompileWindows({{"Reader", type, {{key, value}}, {"input"}},
                                                 {"Out", T::Dense, one, {"Reader"}}});
            Check(!invalid.is_valid && ErrorsOf(invalid).find(key) != std::string::npos,
                  "reject invalid " + key + " before unsigned conversion");
        }
        const auto chain = CompileWindows({{"Reader", type, hidden, {"input"}}, {"Out", T::Dense, one, {"Reader"}}});
        Check(chain.is_valid, "a recurrent layer on windows in one chain compiles" + ErrorsOf(chain));
        const auto built = chain.is_valid ? cyxwiz::BuildExecutableFromConfig(chain) : cyxwiz::BuiltExecutableModel{};
        Check(built.ok(), "and its model builds: " + built.error_message);
        Check(std::all_of(chain.graph_plan.edges.begin(), chain.graph_plan.edges.end(),
                          [](const auto& edge) { return edge.rows_as_steps.empty(); }),
              "a chain keeps its layout modules: no edge turns the rows");
    }
    for (const size_t channels : {size_t{1}, size_t{2}}) {
        CheckWindowsByHand(T::LSTM, T::GRU, channels);
        CheckWindowsByHand(T::GRU, T::RNN, channels);
    }
    // A branched graph on windows with no recurrent layer reads plain rows.
    const auto dense = CompileWindows({{"Dense x", T::Dense, three, {"input"}},
                                       {"Dense y", T::Dense, three, {"input"}},
                                       {"Sum", T::Add, {}, {"Dense x", "Dense y"}},
                                       {"Out", T::Dense, one, {"Sum"}}});
    const auto built = dense.is_valid ? cyxwiz::BuildExecutableFromConfig(dense) : cyxwiz::BuiltExecutableModel{};
    Check(dense.is_valid && built.ok(), "Dense branches on windows compile and build" + ErrorsOf(dense) + built.error_message);

    const Graph side = WindowsGraphOf({{"Reader a", T::LSTM, hidden, {"input"}},
                                       {"Reader b", T::GRU, hidden, {"input"}},
                                       {"Sum", T::Add, {}, {"Reader a", "Reader b"}},
                                       {"Out", T::Dense, one, {"Sum"}}},
                                      2);
    const std::string turned = cyxwiz::ExportGraphCode(side.nodes, side.links, cyxwiz::CodeFramework::PyTorch).code;
    const std::string turn = "x = x.reshape(x.size(0), 2, -1).transpose(1, 2)";
    const size_t once = turned.find(turn);
    Check(once != std::string::npos && turned.find(turn, once + 1) != std::string::npos,
          "the PyTorch export turns the rows for each of the two readers");
    Check(Has(cyxwiz::ExportGraphCode(side.nodes, side.links, cyxwiz::CodeFramework::PyCyxWiz).code,
              "rows as time steps, and code export writes that for PyTorch only yet"),
          "PyCyxWiz refuses them by name");
}

// The graphs of the fixture's cases, node names as its parameters'.
std::vector<Op> PyTorchGraph(const std::string& name) {
    const auto conv = [](const std::string& node, int filters, int kernel, const char* padding, const std::string& input,
                         int stride = 1) { return Op{node, T::Conv1D, Conv(filters, kernel, padding, stride), {input}}; };
    const Op embedding{"Embedding", T::Embedding, {{"num_embeddings", "15"}, {"embedding_dim", "4"}}, {"input"}};
    const Params last_step = {{"hidden_size", "6"}, {"return_sequences", "false"}};
    const auto encoder = [](int width, int feedforward) {
        return Params{{"d_model", std::to_string(width)}, {"num_heads", "2"}, {"dropout", "0"}, {"ffn_dropout", "0"},
                      {"dim_feedforward", std::to_string(feedforward)}};
    };
    std::vector<Op> ops = {embedding};
    if (name == "text_cnn_345_padded") {
        for (const char* k : {"3", "4", "5"}) {
            const std::string n = k;
            ops.push_back(conv("Conv " + n, 5, std::stoi(n), "valid", "Embedding"));
            ops.push_back({"Act " + n, T::ReLU, {}, {"Conv " + n}});
            ops.push_back({"Pool " + n, T::GlobalMaxPool, {}, {"Act " + n}});
        }
        ops.push_back({"Join 34", T::Concatenate, {{"dim", "1"}}, {"Pool 3", "Pool 4"}});
        ops.push_back({"Join", T::Concatenate, {{"dim", "1"}}, {"Join 34", "Pool 5"}});
    } else if (name == "conv1d_residual_padded" || name == "conv1d_residual_strided") {
        const bool strided = name == "conv1d_residual_strided";
        ops.push_back(conv("Conv a", 5, 3, "same", "Embedding", strided ? 2 : 1));
        ops.push_back({"Act", T::ReLU, {}, {"Conv a"}});
        ops.push_back(strided ? conv("Conv b", 5, 1, "same", "Embedding", 2) : conv("Conv b", 5, 5, "same", "Act"));
        ops.push_back({"Sum", T::Add, {}, {"Act", "Conv b"}});
        ops.push_back({"Join", T::GlobalAvgPool, {}, {"Sum"}});
    } else if (name == "flatten_two_branches") {
        ops = {conv("Conv a", 3, 3, "valid", "input"), {"Flat a", T::Flatten, {}, {"Conv a"}},
               conv("Conv b", 4, 5, "same", "input"),  {"Half", T::MaxPool1D, kHalf, {"Conv b"}},
               {"Flat b", T::Flatten, {}, {"Half"}},
               {"Join", T::Concatenate, {{"dim", "1"}}, {"Flat a", "Flat b"}}};
    } else if (name == "lstm_beside_conv1d") {
        ops.push_back({"Reader", T::LSTM, last_step, {"Embedding"}});
        ops.push_back(conv("Conv", 5, 3, "same", "Embedding"));
        ops.push_back({"Act", T::ReLU, {}, {"Conv"}});
        ops.push_back({"Pool", T::GlobalMaxPool, {}, {"Act"}});
        ops.push_back({"Join", T::Concatenate, {{"dim", "1"}}, {"Reader", "Pool"}});
    } else if (name == "conv1d_into_lstm") {
        ops.push_back(conv("Conv", 5, 5, "valid", "Embedding", 2));
        ops.push_back({"Act", T::ReLU, {}, {"Conv"}});
        ops.push_back({"Reader", T::LSTM, last_step, {"Act"}});
    } else if (name == "conv1d_into_transformer") {
        ops.push_back(conv("Conv", 6, 5, "valid", "Embedding"));
        ops.push_back({"Encoder", T::TransformerEncoder, encoder(6, 12), {"Conv"}});
        ops.push_back({"Pool", T::GlobalAvgPool, {}, {"Encoder"}});
    } else if (name == "conv1d_after_transformer") {
        ops.push_back({"Encoder", T::TransformerEncoder, encoder(4, 8), {"Embedding"}});
        ops.push_back(conv("Conv", 5, 3, "same", "Encoder"));
        ops.push_back({"Norm", T::LayerNorm, {}, {"Conv"}});
        ops.push_back({"Reader", T::LSTM, last_step, {"Norm"}});
    } else {
        throw std::runtime_error("no graph for the fixture's case " + name);
    }
    const std::string last = ops.back().name;
    ops.push_back({"Out", T::Dense, kScoresParams, {last}});
    return ops;
}

// Trains each case as the fixture's torch model was: the first step's output
// and gradients, every step's loss, the parameters after the kept steps. A
// learning rate 1.1 times as large must miss the last ones.
void CheckPyTorch() {
    using json = nlohmann::json;
    std::ifstream file(fs::path(CYXWIZ_SOURCE_ROOT) /
                       "cyxwiz-engine/tests/computation_truth/fixtures/conv1d_paths_pytorch.json");
    Check(file.good(), "the PyTorch fixture opens (generate_conv1d_paths_fixtures.py writes it)");
    if (!file.good()) return;
    const json fixture = json::parse(file);
    const double atol = fixture.at("tolerance").at("atol").get<double>();
    const double rtol = fixture.at("tolerance").at("rtol").get<double>();
    const double momentum = fixture.at("optimizer").at("momentum").get<double>();
    const auto shape_of = [](const json& value) { return value.at("shape").get<std::vector<size_t>>(); };
    const auto floats = [&](const json& value) {
        const auto values = value.at("values").get<std::vector<float>>();
        return cyxwiz::Tensor(shape_of(value), values.data());
    };
    // How many tolerances the worst value is off by.
    const auto apart = [&](const cyxwiz::Tensor& ours, const json& expected) {
        const auto theirs = expected.at("values").get<std::vector<double>>();
        const auto values = Host(ours);
        if (ours.Shape() != shape_of(expected) || values.size() != theirs.size()) return double{INFINITY};
        double worst = 0.0;
        for (size_t i = 0; i < theirs.size(); ++i) {
            const double off = std::fabs(values[i] - theirs[i]) / (atol + rtol * std::fabs(theirs[i]));
            worst = std::isnan(off) ? INFINITY : std::max(worst, off);
        }
        return worst;
    };
    // The worst of a map of named values against the modules' own.
    const auto worst_of = [&](const json& expected, const std::map<std::string, cyxwiz::Module*>& modules,
                              bool gradients, std::string& where) {
        double worst = 0.0;
        for (const auto& [key, value] : expected.items()) {
            const size_t slash = key.find('/');
            const auto module = modules.find(key.substr(0, slash));
            double off = INFINITY;
            if (module != modules.end()) {
                const auto values = gradients ? module->second->GetGradients() : module->second->GetParameters();
                const auto found = values.find(key.substr(slash + 1));
                if (found != values.end()) off = apart(found->second, value);
            }
            if (off > worst) {
                worst = off;
                where = key;
            }
        }
        return worst;
    };
    for (const json& c : fixture.at("cases")) {
        const std::string name = c.at("name").get<std::string>();
        const json& batches = c.at("batches");
        const bool tokens = batches.at(0).contains("lengths");
        const size_t width = batches.at(0).at("input").at("shape").at(1).get<size_t>();
        auto config = CompileCase(false, PyTorchGraph(name), "[" + std::to_string(width) + "]");
        if (tokens) config.token_padding = cyxwiz::TokenPadding{0};
        Check(config.is_valid, "PyTorch " + name + ": compiles " + ErrorsOf(config));
        if (!config.is_valid) continue;

        // The most tolerances off after the last kept step, at this rate.
        const auto train = [&](double learning_rate, bool compare) {
            auto built = cyxwiz::BuildExecutableFromConfig(config);
            if (!built.ok()) {
                Check(false, "PyTorch " + name + ": builds " + built.error_message);
                return double{INFINITY};
            }
            const auto modules = ModulesByNode(built);
            for (const auto& [node, module] : modules) {
                auto parameters = module->GetParameters();
                for (auto& [key, value] : parameters) value = floats(c.at("parameters").at(node + "/" + key));
                module->SetParameters(parameters);
            }
            cyxwiz::SGDOptimizer optimizer(learning_rate, momentum);
            cyxwiz::MSELoss mse;
            built.model->SetTraining(true);
            double loss_apart = 0.0, last = INFINITY;
            const json& losses = c.at("losses");
            for (size_t step = 1; step <= losses.size(); ++step) {
                const json& batch = batches.at((step - 1) % batches.size());
                cyxwiz::Tensor input;
                if (tokens) {
                    const auto ids = batch.at("input").at("values").get<std::vector<int32_t>>();
                    input = cyxwiz::Tensor(shape_of(batch.at("input")), ids.data(), cyxwiz::DataType::Int32);
                    const auto lengths = batch.at("lengths").get<std::vector<int32_t>>();
                    built.model->SetSequenceLengths(std::make_shared<const cyxwiz::SequenceLengths>(
                        cyxwiz::Tensor({lengths.size()}, lengths.data(), cyxwiz::DataType::Int32), width));
                } else {
                    input = floats(batch.at("input"));
                }
                const cyxwiz::Tensor target = floats(batch.at("target"));
                const cyxwiz::Tensor output = built.model->Forward(input);
                const double loss = mse.Forward(output, target).ReadData<float>()[0], expected = losses[step - 1].get<double>();
                loss_apart = std::max(loss_apart, std::fabs(loss - expected) / (atol + rtol * std::fabs(expected)));
                (void)built.model->Backward(mse.Backward(output, target));
                std::string where;
                if (compare && step == 1) {
                    const double off = apart(output, c.at("output"));
                    Check(off <= 1.0, "PyTorch " + name + ": the output (" + std::to_string(off) + " tolerances)");
                    const double grads = worst_of(c.at("parameter_gradients"), modules, true, where);
                    Check(grads <= 1.0, "PyTorch " + name + ": every gradient (" + std::to_string(grads) + " tolerances " +
                                            where + ")");
                }
                built.model->UpdateParameters(&optimizer);
                const auto kept = c.at("held").find(std::to_string(step));
                if (kept == c.at("held").end()) continue;
                last = worst_of(*kept, modules, false, where);
                if (compare)
                    Check(last <= 1.0, "PyTorch " + name + ": every parameter after step " + std::to_string(step) + " (" +
                                           std::to_string(last) + " tolerances " + where + ")");
            }
            if (compare)
                Check(loss_apart <= 1.0, "PyTorch " + name + ": the loss of each step (" + std::to_string(loss_apart) +
                                             " tolerances)");
            return last;
        };
        const double rate = fixture.at("optimizer").at("learning_rate").get<double>();
        (void)train(rate, true);
        Check(train(1.1 * rate, false) > 1.0, "PyTorch " + name + ": a learning rate 1.1 times as large misses");
    }
}

}  // namespace

int main() {
    // The test device active in ArrayFire; the modules run there (no training run).
    if (!cyxwiz::test::BeginTrainingOracleTest("test_conv1d_branches")) return 1;
    const fs::path root = fs::temp_directory_path() /
                          ("cyxwiz_conv1d_branches_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    (void)cyxwiz::loaders::All();  // the loaders install the compiler's dataset hooks
    try {
        // Whole clips of kLengths samples, two classes.
        for (size_t i = 0; i < kLengths.size(); ++i)
            cyxwiz::test::WriteAudio(root / (i % 2 ? "high" : "low") / ("r" + std::to_string(i) + ".wav"),
                                     cyxwiz::test::kWav, kRate,
                                     cyxwiz::test::Tone(static_cast<size_t>(kLengths[i]), i % 2 ? 1800.0 : 400.0, kRate));
        Entry entry;
        entry.folder_path = root;
        entry.target_sr = kRate;
        entry.max_duration = kSeconds;
        entry.clip_mode = cyxwiz::AudioClipMode::Whole;
        cyxwiz::LoadAudioManifest(entry);
        cyxwiz::DataRegistry::Instance().RegisterAudioDataset("conv1d_branches", entry);

        std::vector<std::pair<Case, Facts>> table;
        for (const Case& c : Cases()) table.emplace_back(c, Probe(c));
        for (const auto& [c, facts] : table)
            Check(facts.right, c.name + " gives the numbers of its layers run by hand (" + facts.outcome + ")");
        CheckRefusals();
        CheckPadding();
        CheckFlattenPadding();
        cyxwiz::DataRegistry::Instance().UnregisterAudioDataset("conv1d_branches");
        CheckRecurrentOnWindows();
        CheckChainsOnWindows();
        CheckRowsWithNoStep();
        CheckPyTorch();
    } catch (const std::exception& e) {
        Check(false, std::string("threw: ") + e.what());
    }
    std::error_code ignored;
    fs::remove_all(root, ignored);
    if (failures > 0) {
        std::cerr << failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "Conv1D branches passed\n";
    return 0;
}
