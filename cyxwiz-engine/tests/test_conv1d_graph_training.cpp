// Conv1D graphs through the Engine's own path (TOFIX140), against PyTorch.
// GraphCompiler resolves the sequence section (sequence_conv_section.h),
// ModelBuilder builds it, and the built model - with torch's parameters set
// on it - gives torch's output and parameter gradients for both ways a
// sequence enters: the input rows (Conv1D first) and an Embedding's output
// (fixtures/conv1d_graph_pytorch.json, generate_conv1d_graph_fixtures.py).
// Also: compiled shapes, the time-series row layout, the compiler's refusals,
// a section Batch Norm in a built model (the padding changes no bit; evaluation
// uses the running estimates), and a Conv1D graph training with the
// TrainingExecutor. The section's Flatten on a batch-first [N,L,C] input gives
// the same rows (CheckFlattenAxes).
//
// The chains' modules and parameter names are pinned (CheckChains). Their
// numbers are bit-exact on one device and build only, so no file of them is
// committed: --save-chains <folder> writes them before a change to the
// Conv1D layers, --match-chains <folder> compares after it (same device).
#include "oracle/training_oracle_test.h"
#include "../src/core/arrow_dataset.h"
#include "../src/core/compiled_node_presentation.h"
#include "../src/core/debug_run_paths.h"
#include "../src/core/execution_device_context.h"
#include "../src/core/execution_device_preferences.h"
#include "../src/core/graph_compiler.h"
#include "../src/core/graph_compiler_dataset_hooks.h"
#include "../src/core/model_builder.h"
#include "../src/core/sequence_conv_section.h"
#include "../src/core/spatial_head_module.h"
#include "../src/core/training_executor.h"
#include "../src/core/weight_match.h"
#include "../src/core/weight_start.h"
#include "route_qualification_test_fixture.h"

#include <cyxwiz/device.h>
#include <cyxwiz/sequence_lengths.h>
#include <cyxwiz/sequential.h>

#include <arrow/api.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace {

using json = nlohmann::json;

void Check(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << "\n";
        std::exit(1);
    }
}

std::string ShapeText(const std::vector<size_t>& shape) {
    std::string text;
    for (size_t d : shape) text += (text.empty() ? "" : ", ") + std::to_string(d);
    return "[" + text + "]";
}

std::filesystem::path FixturePath(const char* argv0) {
    const auto beside = std::filesystem::path(argv0).parent_path() / "computation_truth_fixtures" /
                        "conv1d_graph_pytorch.json";
    if (std::filesystem::exists(beside)) return beside;
    return CYXWIZ_CONV1D_GRAPH_FIXTURE;
}

gui::NodePin Pin(int id, gui::PinType type, const std::string& name, bool is_input) {
    gui::NodePin pin;
    pin.id = id;
    pin.type = type;
    pin.name = name;
    pin.is_input = is_input;
    return pin;
}

// Model nodes: input pin id*100+1, output pin id*100+11.
gui::MLNode Layer(int id, gui::NodeType type, const std::string& name, std::map<std::string, std::string> params = {}) {
    gui::MLNode node;
    node.id = id;
    node.type = type;
    node.name = name;
    node.inputs = {Pin(id * 100 + 1, gui::PinType::Tensor, "Input", true)};
    node.outputs = {Pin(id * 100 + 11, gui::PinType::Tensor, "Output", false)};
    node.parameters = std::move(params);
    return node;
}

gui::NodeLink Link(int id, int from_node, int from_pin, int to_node, int to_pin) {
    gui::NodeLink link;
    link.id = id;
    link.from_node = from_node;
    link.from_pin = from_pin;
    link.to_node = to_node;
    link.to_pin = to_pin;
    return link;
}

struct Graph {
    std::vector<gui::MLNode> nodes;
    std::vector<gui::NodeLink> links;
};

// Data (features wide) -> model layers in order -> MSE -> SGD.
Graph Chain(size_t features, const std::vector<gui::MLNode>& model) {
    Graph g;
    gui::MLNode data;
    data.id = 1;
    data.type = gui::NodeType::DataInput;
    data.name = "Data";
    data.outputs = {Pin(111, gui::PinType::Tensor, "Data", false), Pin(112, gui::PinType::Labels, "Labels", false)};
    data.parameters = {{"dataset_name", "conv1d_rows"}, {"shape", "[" + std::to_string(features) + "]"}};
    gui::MLNode loss;
    loss.id = 90;
    loss.type = gui::NodeType::MSELoss;
    loss.name = "MSE";
    loss.inputs = {Pin(9001, gui::PinType::Tensor, "Predictions", true), Pin(9002, gui::PinType::Labels, "Targets", true)};
    loss.outputs = {Pin(9011, gui::PinType::Loss, "Loss", false)};
    gui::MLNode sgd;
    sgd.id = 91;
    sgd.type = gui::NodeType::SGD;
    sgd.name = "SGD";
    sgd.inputs = {Pin(9101, gui::PinType::Loss, "Loss", true)};
    sgd.outputs = {Pin(9111, gui::PinType::Optimizer, "State", false)};
    sgd.outputs[0].is_required = false;
    sgd.parameters = {{"learning_rate", "0.05"}, {"momentum", "0"}};
    g.nodes = {data};
    int from_node = 1, from_pin = 111, link_id = 1;
    for (const auto& layer : model) {
        g.nodes.push_back(layer);
        g.links.push_back(Link(link_id++, from_node, from_pin, layer.id, layer.inputs[0].id));
        from_node = layer.id;
        from_pin = layer.outputs[0].id;
    }
    g.nodes.push_back(loss);
    g.nodes.push_back(sgd);
    g.links.push_back(Link(link_id++, from_node, from_pin, 90, 9001));
    g.links.push_back(Link(link_id++, 1, 112, 90, 9002));
    g.links.push_back(Link(link_id++, 90, 9011, 91, 9101));
    return g;
}

cyxwiz::TrainingConfiguration Compile(const Graph& graph) {
    cyxwiz::GraphCompiler compiler;
    return compiler.Compile(graph.nodes, graph.links, true);
}

void PrintIssues(const cyxwiz::TrainingConfiguration& config) {
    for (const auto& issue : config.issues) {
        std::cerr << "  issue(" << (issue.level == cyxwiz::IssueLevel::Error ? "error" : "note") << "): "
                  << issue.node_name << ": " << issue.message << "\n";
    }
}

cyxwiz::TrainingConfiguration CompileValid(const Graph& graph, const std::string& what) {
    auto config = Compile(graph);
    if (!config.is_valid) PrintIssues(config);
    Check(config.is_valid, what + " compiles");
    return config;
}

const cyxwiz::CompiledLayer& LayerNamed(const cyxwiz::TrainingConfiguration& config, const std::string& name) {
    for (const auto& layer : config.layers) {
        if (layer.name == name) return layer;
    }
    Check(false, "compiled layer missing: " + name);
    return config.layers.front();
}

void CheckRefused(const Graph& graph, const std::string& node, const std::string& text, const std::string& what) {
    const auto config = Compile(graph);
    bool reported = false;
    for (const auto& issue : config.issues) {
        if (issue.level == cyxwiz::IssueLevel::Error && issue.node_name == node &&
            issue.message.find(text) != std::string::npos) {
            reported = true;
        }
    }
    if (!reported) PrintIssues(config);
    Check(!config.is_valid && reported, what + ": refused on '" + node + "' with '" + text + "'");
}

gui::MLNode Conv(int id, const std::string& name, int filters, int kernel, const std::string& padding) {
    return Layer(id, gui::NodeType::Conv1D, name,
                 {{"filters", std::to_string(filters)}, {"kernel_size", std::to_string(kernel)}, {"stride", "1"},
                  {"padding", padding}});
}

void CheckShapesAndRefusals() {
    // Table rows: one channel of 10 values.
    auto config = CompileValid(Chain(10, {Conv(3, "Conv", 4, 3, "same"), Layer(4, gui::NodeType::ReLU, "ReLU"),
                                          Layer(5, gui::NodeType::Flatten, "Flatten"),
                                          Layer(6, gui::NodeType::Dense, "Dense", {{"units", "3"}})}),
                               "rows -> Conv1D -> Flatten -> Dense");
    Check(LayerNamed(config, "Conv").input_shape == std::vector<size_t>{10, 1} &&
              LayerNamed(config, "Conv").output_shape == std::vector<size_t>{10, 4},
          "Conv1D reads the rows as [10, 1] and gives [10, 4], got " + ShapeText(LayerNamed(config, "Conv").output_shape));
    Check(LayerNamed(config, "Flatten").output_shape == std::vector<size_t>{40}, "Flatten -> 40");
    const auto section = cyxwiz::ResolveSequenceConvSection(config);
    Check(section && section->from_rows && section->features == 40 && !section->global_pool,
          "the sequence section opens on the rows and ends at Flatten with 40 features");

    // Time-series windows: blocks of input_width values per feature.
    config.sequence_input_shape = {8, 3};
    Check(cyxwiz::SequenceInputSample(config) == std::vector<size_t>{8, 3},
          "a time-series window of width 8 over 3 features is an [8, 3] sequence");

    // Stride and valid padding: L_out = floor((10 - 5) / 2) + 1 = 3.
    auto strided = Conv(3, "Conv", 2, 5, "valid");
    strided.parameters["stride"] = "2";
    config = CompileValid(Chain(10, {strided, Layer(5, gui::NodeType::GlobalAvgPool, "GAP"),
                                     Layer(6, gui::NodeType::Dense, "Dense", {{"units", "1"}})}),
                          "Conv1D stride 2 -> Global Avg Pool");
    Check(LayerNamed(config, "Conv").output_shape == std::vector<size_t>{3, 2}, "valid k5 s2 over 10 -> [3, 2]");
    Check(LayerNamed(config, "GAP").output_shape == std::vector<size_t>{2}, "Global Avg Pool over [3, 2] -> [2]");

    CheckRefused(Chain(10, {Layer(2, gui::NodeType::Dense, "Dense first", {{"units", "6"}}), Conv(3, "Conv", 4, 3, "same"),
                            Layer(5, gui::NodeType::Flatten, "Flatten"), Layer(6, gui::NodeType::Dense, "Dense", {{"units", "1"}})}),
                 "Conv", "needs a sequence [steps, features] and gets [6]", "Conv1D after Dense");
    CheckRefused(Chain(10, {Conv(3, "Conv", 4, 3, "same"), Layer(6, gui::NodeType::Dense, "Dense", {{"units", "1"}})}),
                 "Dense", "a Conv1D's or a pool's steps reach it: use Time Distributed", "Dense straight after Conv1D");
    CheckRefused(Chain(10, {Conv(3, "Conv", 4, 3, "same"), Layer(5, gui::NodeType::Flatten, "Flatten"),
                            Conv(4, "Conv 2", 4, 3, "same"), Layer(6, gui::NodeType::Dense, "Dense", {{"units", "1"}})}),
                 "Conv 2", "needs a sequence [steps, features] and gets [40]", "Conv1D after Flatten");
    CheckRefused(Chain(4, {Conv(3, "Conv", 4, 7, "valid"), Layer(5, gui::NodeType::Flatten, "Flatten"),
                           Layer(6, gui::NodeType::Dense, "Dense", {{"units", "1"}})}),
                 "Conv", "does not fit", "a kernel longer than the sequence");
}

// Dilation, groups and the 1-D pools (TOFIX251 251.10b): torch's length
// rule through the section, the windows each layer reads its lengths
// through, the built model's shape, and the refusals. Fail-first: dilation
// and groups were not node parameters (a dilated graph computed dilation 1),
// and Max / Avg Pool 1D did not exist.
void CheckDilationGroupsAndPools() {
    const auto conv = [](int id, const std::string& name, std::map<std::string, std::string> params) {
        return Layer(id, gui::NodeType::Conv1D, name, std::move(params));
    };
    // 20 rows -> Conv1D k3 d2 valid: 20 - 2 x 2 = 16 -> Max Pool 1D 2: 8 ->
    // Conv1D k3 same groups 2: 8 -> Avg Pool 1D 3 s1 p1: 8 -> max over 8 -> Dense
    const Graph graph = Chain(20, {conv(3, "Dilated", {{"filters", "6"}, {"kernel_size", "3"}, {"dilation", "2"},
                                                       {"padding", "valid"}}),
                                   Layer(4, gui::NodeType::ReLU, "ReLU"),
                                   Layer(5, gui::NodeType::MaxPool1D, "Max", {{"pool_size", "2"}, {"stride", "2"}}),
                                   conv(6, "Grouped", {{"filters", "4"}, {"kernel_size", "3"}, {"groups", "2"},
                                                       {"padding", "same"}}),
                                   Layer(7, gui::NodeType::AvgPool1D, "Avg", {{"pool_size", "3"}, {"stride", "1"},
                                                                               {"padding", "1"}}),
                                   Layer(8, gui::NodeType::GlobalMaxPool, "Close"),
                                   Layer(9, gui::NodeType::Dense, "Dense", {{"units", "3"}})});
    const auto config = CompileValid(graph, "rows -> dilated Conv1D -> Max Pool 1D -> grouped Conv1D -> Avg Pool 1D");
    if (!config.is_valid) return;
    Check(LayerNamed(config, "Dilated").output_shape == std::vector<size_t>{16, 6} &&
              LayerNamed(config, "Max").output_shape == std::vector<size_t>{8, 6} &&
              LayerNamed(config, "Grouped").output_shape == std::vector<size_t>{8, 4} &&
              LayerNamed(config, "Avg").output_shape == std::vector<size_t>{8, 4} &&
              LayerNamed(config, "Close").output_shape == std::vector<size_t>{4},
          "torch's length rule through the section: [16, 6], [8, 6], [8, 4], [8, 4], [4]");
    const auto section = cyxwiz::ResolveSequenceConvSection(config);
    // `windows` runs from the model's input to the close (index = layer index).
    const size_t close = section ? section->close_index : 0;
    Check(section && section->global_pool && config.layers[close].name == "Close" &&
              section->windows.size() == close + 1 && section->windows[section->open_index].empty() &&
              section->windows[close].size() == 4 && section->windows[close][0].dilation == 2 &&
              section->windows[close][1].stride == 2 && section->windows[close][3].padding == 1,
          "each section layer knows the windows before it: the close reads its lengths through all four");
    auto built = cyxwiz::BuildExecutableFromConfig(config);
    Check(built.ok(), "ModelBuilder builds the section: " + built.error_message);
    if (built.ok()) {
        std::vector<float> rows(2 * 20, 0.5f);
        const auto y = built.model->Forward(cyxwiz::Tensor({2, 20}, rows.data()));
        Check(y.Shape() == std::vector<size_t>{2, 3}, "the built section gives [2, 3], got " + ShapeText(y.Shape()));
    }

    // "same" keeps the length at any dilation: padding dilation (k - 1) / 2.
    const auto same = CompileValid(Chain(20, {conv(3, "Same", {{"filters", "2"}, {"kernel_size", "5"}, {"dilation", "3"},
                                                               {"padding", "same"}}),
                                              Layer(5, gui::NodeType::Flatten, "Flatten"),
                                              Layer(6, gui::NodeType::Dense, "Dense", {{"units", "1"}})}),
                                   "Conv1D k5 d3 same");
    if (same.is_valid)
        Check(LayerNamed(same, "Same").output_shape == std::vector<size_t>{20, 2}, "k5 d3 'same' keeps 20 steps");

    const auto dense = [](int id) { return Layer(id, gui::NodeType::Dense, "Dense", {{"units", "1"}}); };
    CheckRefused(Chain(20, {conv(3, "Conv", {{"filters", "4"}}), Layer(5, gui::NodeType::Flatten, "Flatten"),
                            Layer(6, gui::NodeType::AvgPool1D, "Late", {{"pool_size", "2"}}), dense(7)}),
                 "Late", "needs a sequence [steps, features] and gets [72]", "Avg Pool 1D after the section's Flatten");
    CheckRefused(Chain(20, {conv(3, "Conv", {{"filters", "6"}, {"groups", "4"}}), Layer(5, gui::NodeType::Flatten, "Flatten"),
                            dense(6)}),
                 "Conv", "groups 4 must divide the 6 filters", "groups that do not divide the filters");
    CheckRefused(Chain(20, {conv(3, "Conv", {{"filters", "4"}, {"groups", "2"}}), Layer(5, gui::NodeType::Flatten, "Flatten"),
                            dense(6)}),
                 "Conv", "must divide the 1 input channels", "groups that do not divide the rows' one channel");
    CheckRefused(Chain(6, {conv(3, "Conv", {{"filters", "4"}, {"kernel_size", "3"}, {"dilation", "3"}, {"padding", "valid"}}),
                           Layer(5, gui::NodeType::Flatten, "Flatten"), dense(6)}),
                 "Conv", "at dilation 3 does not fit", "a dilated kernel longer than the sequence");
    CheckRefused(Chain(6, {conv(3, "Conv", {{"filters", "4"}}), Layer(4, gui::NodeType::MaxPool1D, "Big", {{"pool_size", "9"}}),
                           Layer(5, gui::NodeType::Flatten, "Flatten"), dense(6)}),
                 "Big", "does not fit", "a pool longer than the sequence");
    // Chains that form no section run batch-first (TOFIX251 251.20a;
    // test_conv1d_branches has their numbers).
    for (const auto& [chain, what] :
         {std::pair{Chain(20, {Layer(2, gui::NodeType::MaxPool1D, "Early", {{"pool_size", "2"}}),
                               conv(3, "Conv", {{"filters", "4"}}), Layer(5, gui::NodeType::Flatten, "Flatten"), dense(6)}),
                    "Max Pool 1D before the first Conv1D"},
          std::pair{Chain(20, {conv(3, "Conv", {{"filters", "4"}}), Layer(4, gui::NodeType::LayerNorm, "Norm"),
                               Layer(5, gui::NodeType::Flatten, "Flatten"), dense(6)}),
                    "a Layer Norm between a Conv1D and its Flatten"}}) {
        const auto on_paths = CompileValid(chain, what);
        Check(on_paths.is_valid && !cyxwiz::ResolveSequenceConvSection(on_paths) && cyxwiz::RunsOnSequencePaths(on_paths),
              std::string(what) + " runs on sequence paths");
    }
}

cyxwiz::Tensor ReadFloat(const json& fixture) {
    const auto shape = fixture.at("shape").get<std::vector<size_t>>();
    const auto values = fixture.at("values").get<std::vector<float>>();
    return cyxwiz::Tensor(shape, values.data(), cyxwiz::DataType::Float32);
}

void CheckClose(const cyxwiz::Tensor& actual, const json& expected, const json& tolerance, const std::string& what) {
    const auto shape = expected.at("shape").get<std::vector<size_t>>();
    const auto values = expected.at("values").get<std::vector<float>>();
    Check(actual.NumElements() == values.size(), what + ": " + ShapeText(actual.Shape()) + " vs torch " + ShapeText(shape));
    const float atol = tolerance.at("atol").get<float>();
    const float rtol = tolerance.at("rtol").get<float>();
    const float* data = actual.ReadData<float>();
    for (size_t i = 0; i < values.size(); ++i) {
        if (std::fabs(data[i] - values[i]) > atol + rtol * std::fabs(values[i])) {
            Check(false, what + ": element " + std::to_string(i) + " " + std::to_string(data[i]) + " vs torch " +
                             std::to_string(values[i]));
        }
    }
}

// Sets torch's parameters on the built model's Embedding, Conv1D and Linear
// modules, runs forward and backward, compares with torch.
void CheckPyTorchCase(const json& c, const cyxwiz::TrainingConfiguration& config, const cyxwiz::Tensor& input,
                      const json& tolerance) {
    const std::string name = c.at("name").get<std::string>();
    auto built = cyxwiz::BuildExecutableFromConfig(config);
    Check(built.ok(), name + ": ModelBuilder builds it: " + built.error_message);
    Check(built.model->AsSequentialModel() != nullptr, name + ": a sequential model");
    auto& model = *built.model->AsSequentialModel();
    struct Owner {
        const char* prefix;   // module name prefix
        const char* fixture;  // fixture parameter prefix
        std::vector<std::pair<std::string, std::string>> keys;  // module key, fixture key
    };
    const std::vector<Owner> owners = {
        {"Embedding", "embedding.", {{"weight", "weight"}}},
        {"Conv1D", "conv.", {{"weights", "weights"}, {"bias", "bias"}}},
        {"Linear", "dense.", {{"weight", "weight"}, {"bias", "bias"}}},
    };
    const auto& parameters = c.at("parameters");
    std::map<std::string, cyxwiz::Module*> modules;
    for (size_t i = 0; i < model.Size(); ++i) {
        cyxwiz::Module* module = model.GetModule(i);
        for (const auto& owner : owners) {
            if (module->GetName().rfind(owner.prefix, 0) != 0) continue;
            if (!parameters.contains(std::string(owner.fixture) + owner.keys.front().second)) continue;
            Check(modules.emplace(owner.fixture, module).second, name + ": one " + owner.prefix + " module");
            std::map<std::string, cyxwiz::Tensor> values;
            for (const auto& [module_key, fixture_key] : owner.keys) {
                values[module_key] = ReadFloat(parameters.at(std::string(owner.fixture) + fixture_key));
            }
            module->SetParameters(values);
        }
    }
    for (const auto& owner : owners) {
        if (parameters.contains(std::string(owner.fixture) + owner.keys.front().second)) {
            Check(modules.count(owner.fixture) == 1, name + ": the model has its " + owner.prefix + " module");
        }
    }

    const cyxwiz::Tensor output = model.Forward(input);
    CheckClose(output, c.at("output"), tolerance, name + " output");
    model.Backward(ReadFloat(c.at("grad_output")));
    for (const auto& owner : owners) {
        const auto found = modules.find(owner.fixture);
        if (found == modules.end()) continue;
        const auto gradients = found->second->GetGradients();
        for (const auto& [module_key, fixture_key] : owner.keys) {
            const auto gradient = gradients.find(module_key);
            Check(gradient != gradients.end(), name + ": gradient " + owner.prefix + "." + module_key);
            CheckClose(gradient->second, c.at("parameter_gradients").at(std::string(owner.fixture) + fixture_key),
                       tolerance, name + " gradient " + owner.fixture + fixture_key);
        }
    }
    std::cout << "  ok " << name << "\n";
}

// The rows case started from a PyTorch state-dict (TOFIX223 0.15): the file
// holds torch's own layouts - the Conv1d kernel [Cout, Cin, k] and the Linear
// columns after flatten(1), channel first - which are also the Engine's for a
// Conv1D section, so the loaded model must give torch's output. The loader
// once permuted the kernel to [k, Cin, Cout] and reordered the head's columns
// as channels last.
void CheckWeightsFile(const json& c, const cyxwiz::TrainingConfiguration& config, const json& tolerance) {
    auto fresh = cyxwiz::BuildExecutableFromConfig(config);
    Check(fresh.ok(), "rows_flatten builds for the weights file: " + fresh.error_message);
    cyxwiz::weight_match::Report report;
    std::string error;
    const auto path = std::filesystem::path(CYXWIZ_WEIGHT_FILE_FIXTURES) / "conv1d_rows.pth";
    Check(cyxwiz::StartFromWeightsFile(path, *fresh.model, fresh.module_provenance, report, error),
          "the Conv1D graph starts from the PyTorch state-dict: " + error);
    Check(report.loaded == 2 && report.fresh == 0, "Conv and Dense take their weights: " + report.Summary());
    CheckClose(fresh.model->Forward(ReadFloat(c.at("input"))), c.at("output"), tolerance,
               "rows_flatten output after starting from the PyTorch state-dict");
    std::cout << "  ok rows_flatten from a PyTorch state-dict\n";
}

void CheckPyTorch(const json& fixture) {
    const auto& tolerance = fixture.at("tolerance");
    for (const auto& c : fixture.at("cases")) {
        const auto& g = c.at("graph");
        const std::string name = c.at("name").get<std::string>();
        if (name == "rows_flatten") {
            const size_t features = g.at("features").get<size_t>();
            const auto config = CompileValid(
                Chain(features, {Conv(3, "Conv", g.at("filters").get<int>(), g.at("kernel_size").get<int>(),
                                      g.at("padding").get<std::string>()),
                                 Layer(4, gui::NodeType::ReLU, "ReLU"), Layer(5, gui::NodeType::Flatten, "Flatten"),
                                 Layer(6, gui::NodeType::Dense, "Dense", {{"units", std::to_string(g.at("units").get<int>())}})}),
                name);
            CheckPyTorchCase(c, config, ReadFloat(c.at("input")), tolerance);
            CheckWeightsFile(c, config, tolerance);
        } else {
            const size_t length = g.at("length").get<size_t>();
            const auto config = CompileValid(
                Chain(length,
                      {Layer(2, gui::NodeType::Embedding, "Embedding",
                             {{"num_embeddings", std::to_string(g.at("vocab").get<int>())},
                              {"embedding_dim", std::to_string(g.at("embedding_dim").get<int>())}}),
                       Conv(3, "Conv", g.at("filters").get<int>(), g.at("kernel_size").get<int>(),
                            g.at("padding").get<std::string>()),
                       Layer(4, gui::NodeType::ReLU, "ReLU"),
                       Layer(5, g.at("pool").get<std::string>() == "max" ? gui::NodeType::GlobalMaxPool
                                                                          : gui::NodeType::GlobalAvgPool,
                             "GAP"),
                       Layer(6, gui::NodeType::Dense, "Dense", {{"units", std::to_string(g.at("units").get<int>())}})}),
                name);
            Check(LayerNamed(config, "Conv").input_shape ==
                      std::vector<size_t>{length, g.at("embedding_dim").get<size_t>()},
                  "Conv1D after an Embedding reads [L, E], got " + ShapeText(LayerNamed(config, "Conv").input_shape));
            const auto section = cyxwiz::ResolveSequenceConvSection(config);
            Check(section && !section->from_rows && section->global_pool,
                  "the section opens after the Embedding and ends at the global pool");
            const auto shape = c.at("input").at("shape").get<std::vector<size_t>>();
            const auto ids = c.at("input").at("values").get<std::vector<int32_t>>();
            CheckPyTorchCase(c, config, cyxwiz::Tensor(shape, ids.data(), cyxwiz::DataType::Int32), tolerance);
        }
    }
}

std::vector<float> Host(const cyxwiz::Tensor& tensor) {
    const float* data = tensor.ReadData<float>();
    return std::vector<float>(data, data + tensor.NumElements());
}

bool SameBits(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
}

// Each module's parameters and running statistics, then its gradients.
using ModuleState = std::vector<std::map<std::string, std::vector<float>>>;
ModuleState StateOf(cyxwiz::IExecutableModel& model, bool gradients) {
    ModuleState state(model.LayerCount());
    for (size_t m = 0; m < model.LayerCount(); ++m) {
        cyxwiz::Module* module = model.LayerModule(m);
        if (!module) continue;
        for (const auto& [key, value] : gradients ? module->GetGradients() : module->GetParameters())
            state[m][key] = Host(value);
    }
    return state;
}

// A section Batch Norm in a built model (TOFIX251 251.10d): padded token rows
// -> Embedding -> Conv1D -> Batch Norm -> ReLU -> Max Pool 1D -> Conv1D ->
// Batch Norm -> ReLU -> Global Avg Pool -> Dense, the lengths given as a run
// gives them.
// - What the padding holds changes no bit (training mode: the output, every
//   gradient but the Embedding's, the running statistics). Both batches have
//   the same shape and the same real tokens, so the arithmetic is the same on
//   every CPU; a padded batch is never compared with a row alone (MKL rounds
//   another shape otherwise). The Embedding's table gradient sums each id's
//   rows after a sort by id (sumByKey), and pad positions holding real ids
//   join those groups with rows of 0, so it is compared to 1e-6. Catches: a
//   Conv1D that convolves the pads (its 'same' window reads the step after
//   each row's last), a section layer whose output or gradient at the pads
//   reaches a real step or a statistic.
// - In evaluation, after training passes, each Batch Norm uses its running
//   estimates: a row's output does not depend on the other rows (bit for bit,
//   same batch shape), evaluation leaves the estimates as they are, and the
//   first Batch Norm's output is (x - running mean) / sqrt(running var + eps)
//   * gamma + beta at every real step. Catches: evaluation normalising with
//   the batch's statistics (the module not passing its mode on, the layer
//   ignoring it), running estimates updated in evaluation or never updated in
//   training.
void CheckSectionBatchNorm() {
    std::cout << "a section Batch Norm in a built model\n";
    constexpr size_t kLength = 8, kBatch = 4, kChannels = 6;
    auto config = CompileValid(
        Chain(kLength, {Layer(2, gui::NodeType::Embedding, "Embedding", {{"num_embeddings", "20"}, {"embedding_dim", "4"}}),
                        Conv(3, "Conv", static_cast<int>(kChannels), 3, "same"), Layer(4, gui::NodeType::BatchNorm, "Norm"),
                        Layer(5, gui::NodeType::ReLU, "ReLU"),
                        Layer(6, gui::NodeType::MaxPool1D, "Max", {{"pool_size", "2"}, {"stride", "2"}}),
                        Conv(7, "Conv 2", static_cast<int>(kChannels), 3, "same"),
                        Layer(8, gui::NodeType::BatchNorm, "Norm 2", {{"momentum", "0.3"}}),
                        Layer(9, gui::NodeType::ReLU, "ReLU 2"),
                        Layer(10, gui::NodeType::GlobalAvgPool, "Pool", {{"statistics", "mean"}}),
                        Layer(11, gui::NodeType::Dense, "Dense", {{"units", "3"}})}),
        "Embedding -> Conv1D -> Batch Norm -> ... -> Global Avg Pool -> Dense");
    if (!config.is_valid) return;
    config.token_padding = cyxwiz::TokenPadding{0};
    auto built = cyxwiz::BuildExecutableFromConfig(config);
    Check(built.ok(), "the section with two Batch Norms builds: " + built.error_message);
    if (!built.ok()) return;
    cyxwiz::IExecutableModel& model = *built.model;
    std::vector<size_t> norms;
    size_t embedding = model.LayerCount();
    for (size_t m = 0; m < model.LayerCount(); ++m) {
        const std::string name = model.LayerModule(m) ? model.LayerModule(m)->GetName() : "";
        if (name.rfind("SequenceBatchNorm", 0) == 0) norms.push_back(m);
        if (name.rfind("Embedding", 0) == 0) embedding = m;
    }
    Check(norms.size() == 2 && embedding < model.LayerCount() && model.ReadsSequenceLengths(),
          "both Batch Norms are section Batch Norms and the model reads the lengths");
    if (norms.size() != 2 || embedding == model.LayerCount()) return;

    const std::vector<int32_t> lengths = {8, 6, 4, 3};  // 4, 3, 2, 1 after the pool
    const auto give_lengths = [&] {
        model.SetSequenceLengths(std::make_shared<const cyxwiz::SequenceLengths>(
            cyxwiz::Tensor({kBatch}, lengths.data(), cyxwiz::DataType::Int32), kLength));
    };
    // Token ids 1-19 at the real steps (from `seed`), the pad id 0 after them
    // or, with `fill`, other real ids there.
    const auto ids = [&](size_t seed, size_t fill) {
        std::vector<float> values(kBatch * kLength);
        for (size_t b = 0; b < kBatch; ++b)
            for (size_t t = 0; t < kLength; ++t) {
                const bool real = t < static_cast<size_t>(lengths[b]);
                values[b * kLength + t] = static_cast<float>(
                    real ? 1 + (seed * 7 + b * 5 + t * 3) % 19 : fill == 0 ? 0 : 1 + (b * 11 + t * 13 + fill) % 19);
            }
        return cyxwiz::Tensor({kBatch, kLength}, values.data());
    };
    std::vector<float> upstream_values(kBatch * 3);
    for (size_t i = 0; i < upstream_values.size(); ++i)
        upstream_values[i] = 0.25f * static_cast<float>(std::sin(1.3 * static_cast<double>(i + 1)));
    const cyxwiz::Tensor upstream({kBatch, 3}, upstream_values.data());

    // What the padding holds changes no bit.
    struct Pass {
        std::vector<float> output;
        ModuleState gradients, state;
    };
    const auto start = model.GetParameters();
    const auto pass = [&](size_t fill) {
        model.SetParameters(start);
        model.SetTraining(true);
        give_lengths();
        Pass p;
        p.output = Host(model.Forward(ids(0, fill)));
        model.Backward(upstream);
        p.gradients = StateOf(model, true);
        p.state = StateOf(model, false);
        return p;
    };
    const Pass zero = pass(0);
    for (const size_t fill : {1u, 2u}) {
        const Pass other = pass(fill);
        bool same = SameBits(zero.output, other.output) && zero.gradients.size() == other.gradients.size();
        std::string differs = same ? "" : "the output";
        for (size_t m = 0; m < zero.gradients.size() && same; ++m) {
            for (const auto& [key, values] : zero.gradients[m]) {
                const auto found = other.gradients[m].find(key);
                bool equal = found != other.gradients[m].end() && found->second.size() == values.size();
                if (equal && m == embedding) {
                    for (size_t i = 0; i < values.size(); ++i)
                        equal = equal && std::fabs(values[i] - found->second[i]) <= 1e-6f * (1.0f + std::fabs(values[i]));
                } else {
                    equal = equal && SameBits(values, found->second);
                }
                if (!equal) differs = "the gradient " + key + " of " + model.LayerModule(m)->GetName();
                same = same && equal;
            }
            for (const auto& [key, values] : zero.state[m]) {
                const auto found = other.state[m].find(key);
                const bool equal = found != other.state[m].end() && SameBits(values, found->second);
                if (!equal) differs = key + " of " + model.LayerModule(m)->GetName();
                same = same && equal;
            }
        }
        Check(same, "padding holding real ids (fill " + std::to_string(fill) +
                        ") gives the bits the pad id gives: the output, the gradients, the running statistics" +
                        (same ? std::string() : " (" + differs + " differs)"));
    }

    // Training passes move the running estimates; evaluation uses them.
    model.SetParameters(start);
    model.SetTraining(true);
    for (size_t step = 1; step <= 6; ++step) {
        give_lengths();
        (void)model.Forward(ids(step, 0));
        model.Backward(upstream);
    }
    const ModuleState trained = StateOf(model, false);
    bool moved = true;
    for (const size_t m : norms) {
        const auto& mean = trained[m].at("running_mean");
        const auto& var = trained[m].at("running_var");
        moved = moved && std::any_of(mean.begin(), mean.end(), [](float v) { return std::fabs(v) > 1e-3f; }) &&
                std::any_of(var.begin(), var.end(), [](float v) { return std::fabs(v - 1.0f) > 1e-3f; });
    }
    Check(moved, "training passes move both Batch Norms' running mean off 0 and running variance off 1");

    model.SetTraining(false);
    const cyxwiz::Tensor batch = ids(11, 0);
    std::vector<float> norm_input, norm_output;
    model.SetLayerForwardObserver([&](size_t module_index, const cyxwiz::Tensor& input, const cyxwiz::Tensor& output, float) {
        if (module_index != norms[0]) return;
        norm_input = Host(input);
        norm_output = Host(output);
    });
    give_lengths();
    const std::vector<float> evaluated = Host(model.Forward(batch));
    model.SetLayerForwardObserver(nullptr);
    // The same batch with rows 1-3's real tokens changed: row 0 keeps its bits.
    std::vector<float> changed_ids = Host(batch);
    for (size_t b = 1; b < kBatch; ++b)
        for (size_t t = 0; t < static_cast<size_t>(lengths[b]); ++t)
            changed_ids[b * kLength + t] = static_cast<float>(1 + (b * 3 + t * 7 + 5) % 19);
    give_lengths();
    const std::vector<float> beside = Host(model.Forward(cyxwiz::Tensor({kBatch, kLength}, changed_ids.data())));
    Check(evaluated.size() == kBatch * 3 && beside.size() == evaluated.size() &&
              std::memcmp(evaluated.data(), beside.data(), 3 * sizeof(float)) == 0 &&
              std::memcmp(evaluated.data() + 3, beside.data() + 3, 9 * sizeof(float)) != 0,
          "in evaluation a row's output keeps its bits when the other rows of the batch change (no batch statistic)");
    const ModuleState after = StateOf(model, false);
    bool kept = true;
    for (const size_t m : norms)
        for (const char* key : {"running_mean", "running_var"})
            kept = kept && SameBits(trained[m].at(key), after[m].at(key));
    Check(kept, "evaluation leaves the running estimates as they are");

    const auto& state = trained[norms[0]];
    const auto &mean = state.at("running_mean"), &var = state.at("running_var"), &gamma = state.at("gamma"),
               &beta = state.at("beta");
    bool formula = norm_input.size() == kLength * kChannels * kBatch && norm_output.size() == norm_input.size();
    double worst = 0.0, batch_apart = 0.0;
    for (size_t c = 0; formula && c < kChannels; ++c) {
        double sum = 0.0, count = 0.0;
        for (size_t b = 0; b < kBatch; ++b)
            for (size_t t = 0; t < static_cast<size_t>(lengths[b]); ++t) {
                const size_t i = (t * kChannels + c) * kBatch + b;
                const double expected =
                    (norm_input[i] - mean[c]) / std::sqrt(static_cast<double>(var[c]) + 1e-5) * gamma[c] + beta[c];
                worst = std::max(worst, std::fabs(expected - norm_output[i]) / (1.0 + std::fabs(expected)));
                sum += norm_input[i];
                count += 1.0;
            }
        batch_apart = std::max(batch_apart, std::fabs(sum / count - mean[c]));
    }
    std::printf("    evaluation: worst %.2e from the running-estimate formula; the batch's own means are up to %.3f "
                "from the running means\n",
                worst, batch_apart);
    Check(formula && worst <= 1e-5 && batch_apart > 1e-2,
          "in evaluation the first Batch Norm gives (x - running mean) / sqrt(running var + eps) * gamma + beta at "
          "every real step, and the batch's own statistics would give another output");
}

// The section's Flatten puts step t of channel c at c * L + t of its row
// (torch.flatten of [N,C,L]), a graph's Flatten on [N,L,C] gives the same rows,
// and each Backward undoes it. With lengths the graph's writes 0 after a row's
// own steps, whatever the padding holds, and gives those steps no gradient.
void CheckFlattenAxes() {
    constexpr size_t kSteps = 5, kChannels = 3, kRows = 2;
    std::vector<float> time_first(kSteps * kChannels * kRows), batch_first(time_first.size()), rows(time_first.size());
    for (size_t b = 0; b < kRows; ++b)
        for (size_t t = 0; t < kSteps; ++t)
            for (size_t c = 0; c < kChannels; ++c) {
                const float value = static_cast<float>(100 * b + 10 * c + t);
                time_first[(t * kChannels + c) * kRows + b] = value;
                batch_first[(b * kSteps + t) * kChannels + c] = value;
                rows[b * kChannels * kSteps + c * kSteps + t] = value;
            }
    const cyxwiz::Tensor flat({kRows, kChannels * kSteps}, rows.data());
    const auto check = [&](cyxwiz::Module& flatten, const std::vector<size_t>& shape,
                           const std::vector<float>& values, const std::string& layout) {
        const auto output = flatten.Forward(cyxwiz::Tensor(shape, values.data()));
        Check(output.Shape() == flat.Shape() && Host(output) == rows, "Flatten of " + layout + ": channel by channel");
        const auto gradient = flatten.Backward(flat);
        Check(gradient.Shape() == shape && Host(gradient) == values, "Flatten of " + layout + ": its Backward undoes it");
    };
    cyxwiz::SequenceFlattenModule in_chain;
    cyxwiz::SequenceStepsFlattenModule in_graph;
    check(in_chain, {kSteps, kChannels, kRows}, time_first, "[L,C,N]");
    check(in_graph, {kRows, kSteps, kChannels}, batch_first, "[N,L,C]");

    const int32_t own[kRows] = {5, 2};
    std::vector<float> padded = batch_first, padded_rows = rows, own_steps = batch_first;
    for (size_t t = 2; t < kSteps; ++t)
        for (size_t c = 0; c < kChannels; ++c) {
            padded[(kSteps + t) * kChannels + c] = std::numeric_limits<float>::quiet_NaN();
            own_steps[(kSteps + t) * kChannels + c] = 0.0f;
            padded_rows[kChannels * kSteps + c * kSteps + t] = 0.0f;
        }
    in_graph.SetSequenceLengths(std::make_shared<const cyxwiz::SequenceLengths>(
        cyxwiz::Tensor({kRows}, own, cyxwiz::DataType::Int32), kSteps));
    const auto output = in_graph.Forward(cyxwiz::Tensor({kRows, kSteps, kChannels}, padded.data()));
    Check(Host(output) == padded_rows, "Flatten of [N,L,C] with lengths: 0 after a row's own steps");
    Check(Host(in_graph.Backward(flat)) == own_steps, "Flatten of [N,L,C] with lengths: no gradient to the padding");
}

// A Conv1D chain as users have saved it: its layers, the modules it builds
// (by the start of their names) and its parameter names.
struct SavedChain {
    std::string name;
    size_t width = 0;  // the input row: values, or token ids
    std::vector<int32_t> lengths;  // token rows' real steps; empty: rows of values
    std::vector<gui::MLNode> layers;
    std::vector<std::string> modules;
    std::set<std::string> parameters;
};

std::vector<SavedChain> SavedChains() {
    using Type = gui::NodeType;
    const auto embedding = [] {
        return Layer(2, Type::Embedding, "Embedding", {{"num_embeddings", "20"}, {"embedding_dim", "4"}});
    };
    const auto pool = [](int id, Type type, const char* size, const char* stride, const char* padding) {
        return Layer(id, type, "Pool", {{"pool_size", size}, {"stride", stride}, {"padding", padding}});
    };
    const auto dense = [] { return Layer(20, Type::Dense, "Dense", {{"units", "3"}}); };
    const auto conv = [](int id, std::map<std::string, std::string> params) {
        return Layer(id, Type::Conv1D, "Conv " + std::to_string(id), std::move(params));
    };
    return {
        {"rows_norm_max_flatten", 20, {},
         {Conv(3, "Conv", 4, 3, "same"), Layer(4, Type::BatchNorm, "Norm"), Layer(5, Type::ReLU, "ReLU"),
          pool(6, Type::MaxPool1D, "2", "2", "0"), Layer(7, Type::Flatten, "Flatten"), dense()},
         {"SequenceRows", "Conv1D(", "SequenceBatchNorm(", "ReLU", "MaxPool1D(", "SequenceFlatten", "Linear("},
         {"layer1.bias", "layer1.weights", "layer2.beta", "layer2.gamma", "layer2.running_mean", "layer2.running_var",
          "layer6.bias", "layer6.weight"}},
        {"rows_dilated_grouped_global_max", 20, {},
         {conv(3, {{"filters", "6"}, {"kernel_size", "3"}, {"dilation", "2"}, {"padding", "valid"}}),
          Layer(4, Type::ReLU, "ReLU"), pool(5, Type::MaxPool1D, "2", "2", "0"),
          conv(6, {{"filters", "4"}, {"kernel_size", "3"}, {"groups", "2"}, {"padding", "same"}}),
          pool(7, Type::AvgPool1D, "3", "1", "1"), Layer(8, Type::GlobalMaxPool, "Close"), dense()},
         {"SequenceRows", "Conv1D(", "ReLU", "MaxPool1D(", "Conv1D(", "AvgPool1D(", "SequencePool(max", "Linear("},
         {"layer1.bias", "layer1.weights", "layer4.bias", "layer4.weights", "layer7.bias", "layer7.weight"}},
        {"tokens_padded_norm_global_mean", 9, {9, 6, 4, 2},
         {embedding(), Conv(3, "Conv", 6, 3, "same"), Layer(4, Type::BatchNorm, "Norm"), Layer(5, Type::ReLU, "ReLU"),
          pool(6, Type::MaxPool1D, "2", "2", "0"), Conv(7, "Conv 2", 5, 3, "same"),
          Layer(8, Type::BatchNorm, "Norm 2", {{"momentum", "0.3"}}), Layer(9, Type::ReLU, "ReLU 2"),
          Layer(10, Type::GlobalAvgPool, "Close", {{"statistics", "mean"}}), dense()},
         {"Embedding(", "SequenceChannelsLast", "Conv1D(", "SequenceBatchNorm(", "ReLU", "MaxPool1D(", "Conv1D(",
          "SequenceBatchNorm(", "ReLU", "SequencePool(mean", "Linear("},
         {"layer0.weight", "layer2.bias", "layer2.weights", "layer3.beta", "layer3.gamma", "layer3.running_mean",
          "layer3.running_var", "layer6.bias", "layer6.weights", "layer7.beta", "layer7.gamma", "layer7.running_mean",
          "layer7.running_var", "layer10.bias", "layer10.weight"}},
        {"tokens_padded_strided_avg_flatten", 9, {9, 6, 4, 2},
         {embedding(), conv(3, {{"filters", "5"}, {"kernel_size", "3"}, {"stride", "2"}, {"padding", "valid"}}),
          pool(4, Type::AvgPool1D, "2", "1", "1"), Layer(5, Type::Flatten, "Flatten"), dense()},
         {"Embedding(", "SequenceChannelsLast", "Conv1D(", "AvgPool1D(", "SequenceFlatten", "Linear("},
         {"layer0.weight", "layer2.bias", "layer2.weights", "layer5.bias", "layer5.weight"}},
    };
}

// Fixed values from the element's place: no random draw, no file.
cyxwiz::Tensor WaveLike(const std::vector<size_t>& shape, double scale, double phase) {
    size_t count = 1;
    for (const size_t d : shape) count *= d;
    std::vector<float> values(count);
    for (size_t i = 0; i < count; ++i)
        values[i] = static_cast<float>(scale * std::sin(0.7 * static_cast<double>(i + 1) + phase));
    return cyxwiz::Tensor(shape, values.data());
}

// Each chain keeps its modules and parameter names (a saved model's keys).
// With `save` its numbers and a checkpoint are written there; with `match`
// they are compared bit for bit and the checkpoint is loaded and run.
void CheckChains(const std::filesystem::path& save, const std::filesystem::path& match) {
    constexpr size_t kBatch = 4;
    const std::string device = cyxwiz::test::TrainingTestDevice().name;
    for (const SavedChain& chain : SavedChains()) {
        auto config = CompileValid(Chain(chain.width, chain.layers), chain.name);
        if (!chain.lengths.empty()) config.token_padding = cyxwiz::TokenPadding{0};
        auto built = cyxwiz::BuildExecutableFromConfig(config);
        Check(built.ok(), chain.name + " builds: " + built.error_message);
        cyxwiz::IExecutableModel& model = *built.model;
        cyxwiz::SequentialModel* chain_model = model.AsSequentialModel();
        Check(chain_model != nullptr && chain_model->Size() == chain.modules.size(),
              chain.name + ": a sequential model of " + std::to_string(chain.modules.size()) + " modules");
        for (size_t m = 0; m < chain.modules.size(); ++m) {
            const std::string module = chain_model->GetModule(m)->GetName();
            Check(module.rfind(chain.modules[m], 0) == 0,
                  chain.name + ": module " + std::to_string(m) + " is " + chain.modules[m] + "...), got " + module);
        }
        auto parameters = model.GetParameters();
        std::set<std::string> names;
        for (const auto& [key, value] : parameters) names.insert(key);
        Check(names == chain.parameters, chain.name + ": the parameter names a saved model holds");
        if (save.empty() && match.empty()) continue;

        const auto statistics = model.GetStateParameterNames();
        double phase = 0.0;
        for (auto& [key, value] : parameters)
            if (statistics.count(key) == 0) value = WaveLike(value.Shape(), 0.4, phase += 1.0);
        model.SetParameters(parameters);
        const auto input = [&](size_t step) {
            if (chain.lengths.empty()) return WaveLike({kBatch, chain.width}, 1.5, static_cast<double>(step));
            std::vector<float> ids(kBatch * chain.width, 0.0f);
            for (size_t b = 0; b < kBatch; ++b)
                for (size_t t = 0; t < static_cast<size_t>(chain.lengths[b]); ++t)
                    ids[b * chain.width + t] = static_cast<float>(1 + (step * 7 + b * 5 + t * 3) % 19);
            return cyxwiz::Tensor({kBatch, chain.width}, ids.data());
        };
        const auto forward = [&](cyxwiz::IExecutableModel& of, size_t step) {
            if (!chain.lengths.empty())
                of.SetSequenceLengths(std::make_shared<const cyxwiz::SequenceLengths>(
                    cyxwiz::Tensor({kBatch}, chain.lengths.data(), cyxwiz::DataType::Int32), chain.width));
            return of.Forward(input(step));
        };
        std::map<std::string, std::vector<uint32_t>> results;  // the floats' bits
        const auto keep = [&](const std::string& key, const cyxwiz::Tensor& value) {
            const auto host = Host(value);
            std::vector<uint32_t> bits(host.size());
            if (!host.empty()) std::memcpy(bits.data(), host.data(), host.size() * sizeof(float));
            results[key] = std::move(bits);
        };
        model.SetTraining(true);
        for (size_t step = 0; step < 3; ++step) {
            const std::string at = "batch" + std::to_string(step) + ".";
            keep(at + "output", forward(model, step));
            const auto input_gradient = model.Backward(WaveLike({kBatch, 3}, 0.5, 2.0 + static_cast<double>(step)));
            if (chain.lengths.empty()) keep(at + "input_gradient", input_gradient);
            for (const auto& [key, value] : model.GetGradients()) keep(at + "gradient." + key, value);
            for (const auto& [key, value] : model.GetParameters())
                if (statistics.count(key) != 0) keep(at + key, value);
        }
        model.SetTraining(false);
        keep("evaluation.output", forward(model, 3));

        const std::string file = chain.name + ".json";
        if (!save.empty()) {
            std::filesystem::create_directories(save);
            std::ofstream out(save / file);
            out << json{{"device", device}, {"results", results}}.dump();
            out.close();
            Check(out.good() && chain_model->Save((save / chain.name).string()), chain.name + " is saved");
            std::cout << "  saved " << chain.name << " (" << results.size() << " results, " << device << ")\n";
            continue;
        }
        std::ifstream in(match / file);
        Check(in.good(), "saved chain results: " + (match / file).string());
        const json saved = json::parse(in);
        Check(saved.at("device").get<std::string>() == device, chain.name + " was saved on another device");
        const auto before = saved.at("results").get<std::map<std::string, std::vector<uint32_t>>>();
        Check(before.size() == results.size(), chain.name + ": the same results are kept");
        for (const auto& [key, bits] : before) {
            const auto found = results.find(key);
            Check(found != results.end() && found->second == bits, chain.name + ": " + key + " keeps its bits");
        }
        auto fresh = cyxwiz::BuildExecutableFromConfig(config);
        Check(fresh.ok() && fresh.model->AsSequentialModel()->Load((match / chain.name).string()),
              chain.name + ": the saved checkpoint loads");
        fresh.model->SetTraining(false);
        keep("evaluation.output", forward(*fresh.model, 3));
        Check(results.at("evaluation.output") == before.at("evaluation.output"),
              chain.name + ": the loaded checkpoint gives the saved output's bits");
        std::cout << "  ok " << chain.name << " matches bit for bit (" << before.size() << " results)\n";
    }
}

std::shared_ptr<arrow::Array> Floats(const std::vector<float>& values) {
    arrow::FloatBuilder builder;
    for (float value : values) Check(builder.Append(value).ok(), "append");
    std::shared_ptr<arrow::Array> array;
    Check(builder.Finish(&array).ok(), "finish");
    return array;
}

// A Conv1D graph trains with the TrainingExecutor: 16 rows of 10 values, the
// label is the mean of the first three; the loss falls.
void CheckTraining(const std::filesystem::path& work_dir) {
    constexpr size_t kRows = 16, kFeatures = 10;
    std::vector<std::shared_ptr<arrow::Field>> fields;
    std::vector<std::shared_ptr<arrow::Array>> columns;
    std::vector<float> label(kRows, 0.0f);
    for (size_t f = 0; f < kFeatures; ++f) {
        std::vector<float> column(kRows);
        for (size_t r = 0; r < kRows; ++r) {
            column[r] = static_cast<float>(std::sin(0.7 * static_cast<double>(r + 1) * static_cast<double>(f + 1)));
            if (f < 3) label[r] += column[r] / 3.0f;
        }
        fields.push_back(arrow::field("x" + std::to_string(f), arrow::float32()));
        columns.push_back(Floats(column));
    }
    fields.push_back(arrow::field("label", arrow::float32()));
    columns.push_back(Floats(label));
    auto table = arrow::Table::Make(arrow::schema(fields), columns, kRows);
    auto dataset = std::make_shared<cyxwiz::ArrowDataset>(std::move(table), "conv1d_rows");

    auto config = CompileValid(Chain(kFeatures, {Conv(3, "Conv", 4, 3, "same"), Layer(4, gui::NodeType::ReLU, "ReLU"),
                                                 Layer(5, gui::NodeType::Flatten, "Flatten"),
                                                 Layer(6, gui::NodeType::Dense, "Dense", {{"units", "1"}})}),
                               "the training graph");
    config.dataset_name = "conv1d_rows";
    config.batch_size = 4;
    config.train_ratio = 1.0f;
    config.val_ratio = 0.0f;
    config.test_ratio = 0.0f;
    config.shuffle = false;
    config.num_workers = 0;
    config.model_seed = 52;
    config.save_best_checkpoint = false;
    config.early_stopping_patience = 0;
    config.log_interval = 0;
    config.checkpoint_dir = (work_dir / "checkpoints").string();

    cyxwiz::test::PinTrainingDevice();
    cyxwiz::TrainingExecutor executor(config, cyxwiz::RunBatchers::Table(dataset, "label"));
    cyxwiz::TrainingMetrics metrics;
    bool completed = false;
    executor.Train(12, 4, nullptr, nullptr, [&](const cyxwiz::TrainingMetrics& m) {
        metrics = m;
        completed = true;
    });
    if (!completed) metrics = executor.GetMetrics();
    Check(metrics.terminal_status == "completed",
          "the Conv1D graph trains (" + metrics.terminal_status + ": " + metrics.terminal_reason + ")");
    Check(metrics.loss_history.size() == 12 && metrics.loss_history.back() < metrics.loss_history.front(),
          "the training loss falls: " + std::to_string(metrics.loss_history.front()) + " -> " +
              std::to_string(metrics.loss_history.back()));

    // The section's layout module stands before the Conv1D's own, so module
    // numbers are one ahead of the layers': the parameter counts and the
    // training health still name the layer that holds the weights.
    // Fail-first: Conv counted 0 parameters and its health row read "ReLU".
    const auto name_of = [&](size_t layer) { return layer < config.layers.size() ? config.layers[layer].name : "?"; };
    const auto built = cyxwiz::BuildSequentialFromConfig(config);
    Check(built.model != nullptr, "the training graph builds");
    std::vector<std::pair<std::string, long long>> named;
    for (const auto& [name, tensor] : built.model->GetParameters())
        named.emplace_back(name, static_cast<long long>(tensor.NumElements()));
    std::map<std::string, long long> counts;
    for (const auto& [layer, count] :
         cyxwiz::CountParametersPerLayer(named, cyxwiz::CompiledLayerOfModule(built.module_provenance)))
        counts[name_of(layer)] = count;
    Check(counts == std::map<std::string, long long>{{"Conv", 3 * 1 * 4 + 4}, {"Dense", 40 + 1}},
          "the Conv1D holds its 16 parameters and the Dense its 41 (Conv " + std::to_string(counts["Conv"]) +
              ", Dense " + std::to_string(counts["Dense"]) + ")");
    std::string health_layers;
    Check(!metrics.health.epochs.empty(), "the run recorded its health");
    for (const auto& weight : metrics.health.epochs.back().weights) health_layers += name_of(weight.layer) + " ";
    Check(health_layers == "Conv Dense ", "the health's weight layers are the Conv1D and the Dense: " + health_layers);
}

}  // namespace

int main(int argc, char** argv) {
    if (!cyxwiz::test::BeginTrainingOracleTest("test_conv1d_graph_training")) return 1;
    namespace fs = std::filesystem;
    cyxwiz::GraphCompilerDatasetHooks hooks;
    hooks.is_dataset_registered = [](const std::string&) { return false; };
    cyxwiz::SetGraphCompilerDatasetHooks(hooks);

    const fs::path work_dir = fs::temp_directory_path() / "cyxwiz_conv1d_graph_training";
    fs::remove_all(work_dir);
    fs::create_directories(work_dir);
    const cyxwiz::ScopedDebugRunRootOverrideForTesting debug_root(work_dir / "debug_runs");

    if (argc == 3) {
        const std::string mode = argv[1];
        Check(mode == "--save-chains" || mode == "--match-chains", "unknown argument " + mode);
        CheckChains(mode == "--save-chains" ? argv[2] : "", mode == "--match-chains" ? argv[2] : "");
        fs::remove_all(work_dir);
        return 0;
    }

    std::ifstream in(FixturePath(argv[0]));
    Check(in.good(), "conv1d_graph_pytorch.json is readable");
    const json fixture = json::parse(in);

    CheckShapesAndRefusals();
    CheckDilationGroupsAndPools();
    cyxwiz::test::PinTrainingDevice();
    CheckPyTorch(fixture);
    CheckSectionBatchNorm();
    CheckChains({}, {});
    CheckFlattenAxes();
    CheckTraining(work_dir);

    fs::remove_all(work_dir);
    const std::string device_problem = cyxwiz::test::TrainingDeviceProblem();
    Check(device_problem.empty(), "every run on the requested device: " + device_problem);
    std::cout << "Conv1D graphs match PyTorch and train\n";
    return 0;
}
