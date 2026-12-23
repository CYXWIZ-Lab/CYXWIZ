// Conv1D sections in graphs that branch (TOFIX251 251.10d audit; the feature
// itself is TOFIX255 item 11). Each case is compiled, built and run once on a
// batch with known parameters, and compared with the same layers run by hand:
// the backend modules called one by one, each branch on its own, the merges
// done on the host. Audio is the raw waveform in Whole clip mode (each row its
// own length); rows are table rows of one channel.
//
// The cases: a linear section; a section closed by its pool, then two Dense
// branches added together; a residual inside the section (Conv a -> Conv b ->
// Add(a, b) -> pool); two parallel branches (Conv a -> pool a, Conv b -> pool b,
// concatenated), once with a's filters equal to the input's channels and once
// not. The table says for each what happens: refused at Compile, an error at
// build or run, wrong numbers, or right.
//
// Before the refusal (probe at b6f69cb6a, CPU) the linear sections gave the
// hand-run numbers exactly, and every branching case stopped: at build with
// "GraphExecutableModel module count does not match layer node ids" (the
// builder adds a layout module before the section's first Conv1D, which the
// graph runtime does not expect), or for the parallel rows at Compile on
// Conv b's shape. None gave a wrong number. Asserted now: a linear section
// gives the hand-run numbers, and Compile refuses every branching case by
// name on its first Conv1D. The hand run stays for the branched sections of
// a later version (TOFIX255 item 11).
//
// Recurrent layers on a Time Series Window's rows in a graph that branches:
// the edge turns the rows into steps, once for every layer that reads them,
// and the numbers are those of the layers run by hand.

#include "audio_graph_test_util.h"

#include "../src/core/code_export.h"
#include "../src/core/data_registry.h"
#include "../src/core/global_pool_statistics.h"
#include "../src/core/model_builder.h"
#include "../src/core/sequence_conv_section.h"
#include "../src/core/spatial_head_module.h"
#include "../src/core/spatial_layer_shapes.h"
#include "../src/gui/loaders/data_loader.h"

#include <cyxwiz/sequence_lengths.h>
#include <cyxwiz/sequential.h>

#include <arrow/api.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <exception>
#include <iostream>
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
    bool branches = false;  // a graph that branches: refused at Compile
};

Params Conv(int filters, int kernel, const std::string& padding) {
    return {{"filters", std::to_string(filters)}, {"kernel_size", std::to_string(kernel)}, {"stride", "1"},
            {"padding", padding}};
}

const Params kScoresParams = {{"units", std::to_string(kScoreCount)}};

std::vector<Case> Cases() {
    std::vector<Case> cases;
    for (const bool audio : {true, false}) {
        const std::string kind = audio ? "audio" : "rows";
        cases.push_back({kind + ": linear section", audio,
                         {{"Conv a", T::Conv1D, Conv(4, 3, "valid"), {"input"}},
                          {"Pool a", T::GlobalAvgPool, {}, {"Conv a"}},
                          {"Scores", T::Dense, kScoresParams, {"Pool a"}}},
                         false});
        cases.push_back({kind + ": branches after the close", audio,
                         {{"Conv a", T::Conv1D, Conv(4, 3, "valid"), {"input"}},
                          {"Pool a", T::GlobalAvgPool, {}, {"Conv a"}},
                          {"Dense x", T::Dense, {{"units", "3"}}, {"Pool a"}},
                          {"Dense y", T::Dense, {{"units", "3"}}, {"Pool a"}},
                          {"Sum", T::Add, {}, {"Dense x", "Dense y"}},
                          {"Scores", T::Dense, kScoresParams, {"Sum"}}},
                         true});
        cases.push_back({kind + ": residual inside the section", audio,
                         {{"Conv a", T::Conv1D, Conv(4, 3, "same"), {"input"}},
                          {"Conv b", T::Conv1D, Conv(4, 3, "same"), {"Conv a"}},
                          {"Sum", T::Add, {}, {"Conv a", "Conv b"}},
                          {"Pool", T::GlobalAvgPool, {}, {"Sum"}},
                          {"Scores", T::Dense, kScoresParams, {"Pool"}}},
                         true});
        for (const int a_filters : {1, 4}) {
            cases.push_back({kind + ": parallel branches, a's filters " +
                                 (a_filters == 1 ? std::string("= the input's channels") : "!= the input's channels"),
                             audio,
                             {{"Conv a", T::Conv1D, Conv(a_filters, 3, "valid"), {"input"}},
                              {"Conv b", T::Conv1D, Conv(4, 5, "valid"), {"input"}},
                              {"Pool a", T::GlobalAvgPool, {}, {"Conv a"}},
                              {"Pool b", T::GlobalAvgPool, {}, {"Conv b"}},
                              {"Join", T::Concatenate, {{"dim", "1"}}, {"Pool a", "Pool b"}},
                              {"Scores", T::Dense, kScoresParams, {"Join"}}},
                             true});
        }
    }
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
    for (size_t i = 0; i < built.size(); ++i)
        worst = std::max(worst, std::fabs(static_cast<double>(built[i]) - by_hand[i]) / (1.0 + std::fabs(by_hand[i])));
    return worst;
}

struct Facts {
    std::string compile = "compiles", section, outcome;
    bool right = false;
};

Facts Probe(const Case& c) {
    Facts facts;
    const Graph graph = c.audio ? AudioGraphOf(c) : RowsGraphOf(c);
    // Rows name no loaded dataset: the Data Input's shape gives them.
    const auto config = cyxwiz::GraphCompiler{}.Compile(graph.nodes, graph.links, !c.audio);
    if (!config.is_valid) {
        facts.compile = "refused";
        for (const auto& issue : config.issues)
            if (issue.level == cyxwiz::IssueLevel::Error) {
                facts.outcome = "refused at Compile on '" + issue.node_name + "': " + issue.message;
                break;
            }
        return facts;
    }
    try {
        if (const auto section = cyxwiz::ResolveSequenceConvSection(config)) {
            for (size_t i = section->open_index; i < config.layers.size() && i < section->windows.size(); ++i)
                facts.section += (facts.section.empty() ? "" : ", ") + config.layers[i].name + " after " +
                                 std::to_string(section->windows[i].size());
            facts.section += "; closed by " + (section->close_index < config.layers.size()
                                                   ? config.layers[section->close_index].name
                                                   : std::string("none"));
        }
    } catch (const std::exception& e) {
        facts.section = std::string("the section throws: ") + e.what();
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
    std::map<std::string, cyxwiz::Module*> by_node;
    for (const auto& p : built.module_provenance) {
        if (!p.created()) continue;
        cyxwiz::Module* module = model.LayerModule(*p.module_index);
        if (module && module->HasParameters()) by_node[p.node_name] = module;
    }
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

std::string Errors(const cyxwiz::TrainingConfiguration& config) {
    std::string text;
    for (const auto& issue : config.issues)
        if (issue.level == cyxwiz::IssueLevel::Error) text += " | " + issue.node_name + ": " + issue.message;
    return text;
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
    Check(config.is_valid, name + ": compiles" + Errors(config));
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
    for (const T type : {T::LSTM, T::GRU, T::RNN}) {
        const auto chain = CompileWindows({{"Reader", type, hidden, {"input"}}, {"Out", T::Dense, one, {"Reader"}}});
        Check(chain.is_valid, "a recurrent layer on windows in one chain compiles" + Errors(chain));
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
    Check(dense.is_valid && built.ok(), "Dense branches on windows compile and build" + Errors(dense) + built.error_message);

    const Graph side = WindowsGraphOf({{"Reader a", T::LSTM, hidden, {"input"}},
                                       {"Reader b", T::GRU, hidden, {"input"}},
                                       {"Sum", T::Add, {}, {"Reader a", "Reader b"}},
                                       {"Out", T::Dense, one, {"Sum"}}},
                                      2);
    for (const auto framework : {cyxwiz::CodeFramework::PyTorch, cyxwiz::CodeFramework::PyCyxWiz})
        Check(Has(cyxwiz::ExportGraphCode(side.nodes, side.links, framework).code,
                  "rows as time steps in a graph that branches"),
              "code export refuses the turned windows by name");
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
        std::printf("\n%-62s | %s\n", "case", "outcome");
        for (const auto& [c, facts] : table) {
            std::printf("%-62s | %s\n", c.name.c_str(), facts.outcome.c_str());
            if (!facts.section.empty()) std::printf("%-62s |   windows before each layer: %s\n", "", facts.section.c_str());
        }
        std::printf("\n");
        for (const auto& [c, facts] : table) {
            if (c.branches)
                Check(facts.outcome.rfind("refused at Compile on 'Conv a': 'Conv a' is a Conv1D in a graph that "
                                          "branches",
                                          0) == 0 &&
                          Has(facts.outcome, "Make the graph one chain"),
                      c.name + ": Compile refuses it by name on the first Conv1D (" + facts.outcome + ")");
            else
                Check(facts.right, c.name + " gives the numbers of its layers run by hand (" + facts.outcome + ")");
        }
        cyxwiz::DataRegistry::Instance().UnregisterAudioDataset("conv1d_branches");
        CheckRecurrentOnWindows();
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
