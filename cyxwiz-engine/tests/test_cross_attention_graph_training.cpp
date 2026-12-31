// Cross Attention through the Engine's own path (TOFIX140 Group C), against
// PyTorch: Data Input [T, E] -> Split (and a second Split) -> Cross Attention
// (Query over Key / Value from other branches, different lengths) -> Flatten
// -> Dense -> MSE. The compiler gives every input pin its own shape, the
// GraphExecutableModel feeds the three inputs by pin (links are made in the
// order Value, Key, Query on purpose) and returns one gradient per pin, and
// forward, input gradient and every parameter gradient match
// torch.nn.MultiheadAttention(q, k, v): fixtures/cross_attention_graph_pytorch.json
// (generate_cross_attention_graph_fixtures.py). Also: the compiler's refusals.
#include "cross_attention_graph_test_util.h"
#include "oracle/oracle_test.h"
#include "../src/core/graph_compiler.h"
#include "../src/core/graph_compiler_dataset_hooks.h"
#include "../src/core/graph_executable_model.h"
#include "../src/core/model_builder.h"
#include "../src/core/layer_capture.h"

#include <algorithm>
#include "../src/gui/loaders/data_loader.h"

#include <nlohmann/json.hpp>

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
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

using json = nlohmann::json;
using cyxwiz::test::cross_attention_graph::CrossAttentionGraph;
using cyxwiz::test::cross_attention_graph::Graph;

void Check(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << "\n";
        std::exit(1);
    }
}

std::string ShapeText(const std::vector<size_t>& shape) {
    std::string s = "[";
    for (size_t i = 0; i < shape.size(); ++i) s += (i ? ", " : "") + std::to_string(shape[i]);
    return s + "]";
}

cyxwiz::Tensor ReadTensor(const json& fixture) {
    const auto shape = fixture.at("shape").get<std::vector<size_t>>();
    const auto values = fixture.at("values").get<std::vector<float>>();
    return cyxwiz::Tensor(shape, values.data(), cyxwiz::DataType::Float32);
}

void CheckClose(const cyxwiz::Tensor& actual, const json& expected, const json& tolerance,
                const std::string& what) {
    const auto shape = expected.at("shape").get<std::vector<size_t>>();
    const auto values = expected.at("values").get<std::vector<float>>();
    Check(actual.Shape() == shape, what + ": shape " + ShapeText(actual.Shape()) + " vs PyTorch " + ShapeText(shape));
    const float absolute = tolerance.at("absolute").get<float>();
    const float relative = tolerance.at("relative").get<float>();
    const float* data = actual.ReadData<float>();
    for (size_t i = 0; i < values.size(); ++i) {
        const float diff = std::fabs(data[i] - values[i]);
        Check(diff <= absolute + relative * std::fabs(values[i]),
              what + ": element " + std::to_string(i) + " is " + std::to_string(data[i]) + ", PyTorch " +
                  std::to_string(values[i]));
    }
}

Graph BuildGraph(const json& c) {
    const auto input_shape = c.at("input").at("shape").get<std::vector<size_t>>();
    return CrossAttentionGraph({input_shape[1], input_shape[2]}, c.at("splits").get<std::vector<int>>(),
                               c.at("embed_dim").get<int>(), c.at("num_heads").get<int>(),
                               c.at("head").at("bias").at("shape")[0].get<size_t>(), c.at("kv_separate").get<bool>());
}

size_t LayerIndex(const cyxwiz::TrainingConfiguration& config, gui::NodeType type) {
    for (size_t i = 0; i < config.layers.size(); ++i) {
        if (config.layers[i].type == type) return i;
    }
    Check(false, "compiled layer missing");
    return 0;
}

void PrintIssues(const cyxwiz::TrainingConfiguration& config) {
    for (const auto& issue : config.issues) {
        std::cerr << "  issue(" << (issue.level == cyxwiz::IssueLevel::Error ? "error" : "note") << "): "
                  << issue.node_name << ": " << issue.message << "\n";
    }
}

void RunCase(const json& c) {
    const std::string name = c.at("name").get<std::string>();
    const auto graph = BuildGraph(c);
    cyxwiz::GraphCompiler compiler;
    const auto config = compiler.Compile(graph.nodes, graph.links, true);
    if (!config.is_valid) PrintIssues(config);
    Check(config.is_valid, name + ": the Cross Attention graph compiles");
    Check(config.multi_input_layer_node_ids == std::vector<int>{5}, name + ": Cross Attention runs as a multi-input layer");

    // Even with the expected edge count, two links to Key cannot replace
    // the required Value input. Exercise execution without recompiling.
    auto broken = config;
    for (auto& edge : broken.graph_plan.edges) {
        if (edge.to_node_id == 5 && edge.to_pin_id == 503) edge.to_pin_id = 502;
    }
    auto missing = cyxwiz::BuildExecutableFromConfig(broken);
    Check(missing.ok(), name + ": construct malformed execution fixture");
    bool rejected = false;
    try {
        missing.model->Forward(ReadTensor(c.at("input")));
    } catch (const std::runtime_error& e) {
        rejected = std::string(e.what()).find("unconnected input") != std::string::npos;
    }
    Check(rejected, name + ": reject a missing Value even with three incoming links");

    const size_t attention_index = LayerIndex(config, gui::NodeType::CrossAttention);
    const size_t head_index = LayerIndex(config, gui::NodeType::Dense);
    const size_t query_length = static_cast<size_t>(c.at("splits")[0].get<int>());
    const size_t embed_dim = c.at("embed_dim").get<size_t>();
    Check(config.layers[attention_index].input_shape == std::vector<size_t>{query_length, embed_dim} &&
              config.layers[attention_index].output_shape == std::vector<size_t>{query_length, embed_dim},
          name + ": Cross Attention keeps the Query's shape: " +
              ShapeText(config.layers[attention_index].output_shape));

    auto built = cyxwiz::BuildExecutableFromConfig(config);
    Check(built.ok(), name + ": ModelBuilder builds the graph: " + built.error_message);
    auto* model = dynamic_cast<cyxwiz::GraphExecutableModel*>(built.model.get());
    Check(model != nullptr, name + ": a graph executable");

    std::map<std::string, cyxwiz::Tensor> parameters;
    const std::string attention_prefix = "layer" + std::to_string(attention_index) + ".";
    const std::string head_prefix = "layer" + std::to_string(head_index) + ".";
    for (const auto& [key, value] : c.at("attention").items()) parameters[attention_prefix + key] = ReadTensor(value);
    parameters[head_prefix + "weight"] = ReadTensor(c.at("head").at("weight"));
    parameters[head_prefix + "bias"] = ReadTensor(c.at("head").at("bias"));
    model->SetParameters(parameters);
    model->SetTraining(true);

    const json& tolerance = c.at("tolerance");
    cyxwiz::LayerCapture capture({}, built.module_provenance);
    const auto input = ReadTensor(c.at("input"));
    const cyxwiz::Tensor output = capture.Forward(*model, input);
    const auto& layers = capture.Layers();
    auto attention = std::find_if(layers.begin(), layers.end(), [](const auto& l) { return l.node_id == 5; });
    Check(attention != layers.end() && attention->ports.size() == 4, name + ": Q, K, V and output recorded");
    const size_t steps = input.Shape().at(1);
    const bool separate = c.at("kv_separate").get<bool>();
    const size_t context = (steps - query_length) / (separate ? 2 : 1);
    for (size_t i = 0; i < 3; ++i) {
        const auto& port = attention->ports[i];
        const auto* held = attention->Find(cyxwiz::CapturedTensorRole::Input, port.tensor_name);
        const size_t length = i == 0 ? query_length : context;
        const size_t offset = i == 0 ? 0 : query_length + (i == 2 && separate ? context : 0);
        Check(port.pin_id == 501 + static_cast<int>(i) && held &&
                  held->tensor.Shape() == std::vector<size_t>{input.Shape()[0], length, embed_dim},
              name + ": input shape and pin in declared order");
        for (size_t b = 0; b < input.Shape()[0]; ++b) {
            const float* first = input.ReadData<float>() + (b * steps + offset) * embed_dim;
            Check(std::equal(first, first + length * embed_dim, held->tensor.ReadData<float>() + b * length * embed_dim),
                  name + ": capture matches the source slice for pin " + std::to_string(port.pin_id));
        }
    }
    CheckClose(output, c.at("output"), tolerance, name + " forward");
    const cyxwiz::Tensor grad_input = model->Backward(ReadTensor(c.at("grad_output")));
    CheckClose(grad_input, c.at("grad_input"), tolerance, name + " input gradient (Query and Key / Value parts)");

    const size_t call = static_cast<size_t>(attention - layers.begin());
    capture.RecordModuleTensors(*model);
    const auto gradients = model->GetGradients();
    for (const auto& [key, value] : c.at("attention_grad").items()) {
        const auto found = gradients.find(attention_prefix + key);
        Check(found != gradients.end(), name + ": gradient of " + key);
        CheckClose(found->second, value, tolerance, name + " " + key + " gradient");
        const auto* held = layers[call].Find(cyxwiz::CapturedTensorRole::Gradient, key);
        Check(held != nullptr, name + ": recorded gradient " + key);
        CheckClose(held->tensor, value, tolerance, name + " recorded " + key + " gradient");
    }
    CheckClose(gradients.at(head_prefix + "weight"), c.at("head").at("grad_weight"), tolerance, name + " head weight gradient");
    CheckClose(gradients.at(head_prefix + "bias"), c.at("head").at("grad_bias"), tolerance, name + " head bias gradient");
    std::cout << "  " << name << ": forward, input and parameter gradients match PyTorch\n";
}

void CheckRefused(Graph graph, const std::string& text, const std::string& what) {
    cyxwiz::GraphCompiler compiler;
    const auto config = compiler.Compile(graph.nodes, graph.links, true);
    bool reported = false;
    for (const auto& issue : config.issues) {
        if (issue.level == cyxwiz::IssueLevel::Error && issue.message.find(text) != std::string::npos) reported = true;
    }
    if (!reported) PrintIssues(config);
    Check(!config.is_valid && reported, what + ": refused with '" + text + "'");
}

std::filesystem::path FixturePath(const char* argv0) {
    const auto beside = std::filesystem::path(argv0).parent_path() / "computation_truth_fixtures" /
                        "cross_attention_graph_pytorch.json";
    if (std::filesystem::exists(beside)) return beside;
    return std::filesystem::path(CYXWIZ_CROSS_ATTENTION_GRAPH_FIXTURE);
}

}  // namespace

int main(int, char** argv) {
    if (!cyxwiz::test::BeginOracleTest("test_cross_attention_graph_training")) return 1;
    cyxwiz::GraphCompilerDatasetHooks hooks;
    hooks.is_dataset_registered = [](const std::string&) { return false; };
    cyxwiz::SetGraphCompilerDatasetHooks(hooks);

    std::ifstream in(FixturePath(argv[0]));
    Check(in.good(), "cross_attention_graph_pytorch.json is readable");
    const json fixture = json::parse(in);
    for (const auto& c : fixture.at("cases")) RunCase(c);

    const json& shared = fixture.at("cases").at(0);
    const auto with_attention = [&](const std::string& key, const std::string& value) {
        auto graph = BuildGraph(shared);
        for (auto& node : graph.nodes) {
            if (node.type == gui::NodeType::CrossAttention) node.parameters[key] = value;
        }
        return graph;
    };
    CheckRefused(with_attention("embed_dim", "8"), "embed_dim", "an embed_dim that is not the input width");
    CheckRefused(with_attention("num_heads", "3"), "divide evenly", "heads that do not divide embed_dim");
    CheckRefused(with_attention("num_heads", "2x"), "num_heads", "partial head count");
    CheckRefused(with_attention("dropout", "0.999999999"), "dropout", "dropout rounds to one");
    {
        auto graph = BuildGraph(shared);
        std::erase_if(graph.links, [](const gui::NodeLink& link) { return link.to_node == 5 && link.to_pin == 503; });
        CheckRefused(graph, "Value", "an unconnected Value");
    }

    std::cout << "Cross Attention matches PyTorch: " << fixture.at("cases").size() << " cases\n";
    return 0;
}
