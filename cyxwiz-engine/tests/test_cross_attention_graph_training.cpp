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
#include "../src/core/sequence_length_readers.h"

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

void CheckPaddingRoutes() {
    // Value is field 0, Query field 1, and Key field 2. Reversing the
    // links must not change which mask the downstream self-attention sees.
    using namespace cyxwiz;
    TrainingConfiguration config;
    config.fields = {{"value", 113, FieldRole::Input, true, DataType::Float32, -1, {3, 2}},
                     {"query", 111, FieldRole::Input, true, DataType::Float32, -1, {2, 2}},
                     {"key", 112, FieldRole::Input, true, DataType::Float32, -1, {3, 2}}};
    config.layers.resize(2);
    config.layers[0].type = ::gui::NodeType::CrossAttention;
    config.layers[0].node_id = 5;
    config.layers[1].type = ::gui::NodeType::MultiHeadAttention;
    config.layers[1].node_id = 6;
    auto& plan = config.graph_plan;
    plan.available = true;
    plan.nodes = {{::gui::NodeType::DataInput, 1, "Data", {}, {}, {111, 112, 113}},
                  {::gui::NodeType::CrossAttention, 5, "Cross", {}, {501, 502, 503}, {511}},
                  {::gui::NodeType::MultiHeadAttention, 6, "Self", {}, {601}, {611}}};
    plan.edges = {{1, 113, 5, 503}, {1, 112, 5, 502}, {1, 111, 5, 501}, {5, 511, 6, 601}};
    const auto masks = CrossAttentionLengthInputs(config);
    Check(masks.size() == 1 && masks[0].refusal.empty() && masks[0].key.field == 2 && masks[0].value.field == 0,
          "mask comes from the actual Key and Value pins");
    Check(SequenceLengthsClashes(config).empty() && LayersSequenceLengthsInput(config).at(1) == 1,
          "the next attention gets only Query lengths");
    config.fields[1].lengths_padded = false;
    Check(LayersReadingSequenceLengths(config) == std::vector<bool>{true, false},
          "padded keys with an unpadded Query do not pad the next attention");
    config.fields[0].lengths_padded = false;
    Check(!CrossAttentionLengthInputs(config).at(0).refusal.empty(), "one-sided padding refused");
}

void CheckPaddedGradients() {
    using namespace cyxwiz;
    CrossAttentionModule module(2, 1, 0.0f, false);
    const float eye[] = {1, 0, 0, 1};
    const Tensor identity({2, 2}, eye, DataType::Float32);
    module.SetParameters({{"W_q", identity}, {"W_k", identity}, {"W_v", identity}, {"W_o", identity}});
    // Zero keys give equal weights on valid steps. The second row's last
    // value would dominate its mean if the mask were dropped.
    const float values[] = {2, 4, 6, 8, 10, 12, 3, 5, 7, 9, -99, -99};
    const std::vector<Tensor> inputs{Tensor::Ones({2, 2, 2}), Tensor::Zeros({2, 3, 2}),
                                     Tensor({2, 3, 2}, values, DataType::Float32)};
    const auto lengths = [](int32_t count, size_t width = 3) {
        const int32_t steps[] = {static_cast<int32_t>(width), count};
        return std::make_shared<SequenceLengths>(Tensor({2}, steps, DataType::Int32), width);
    };
    const auto key = CrossAttentionModule::kKeyLengthsSlot;
    const auto value = CrossAttentionModule::kValueLengthsSlot;
    module.SetSequenceLengthsAt(key, lengths(2));
    module.SetSequenceLengthsAt(value, lengths(2));
    const auto out = module.ForwardInputs(inputs);
    Check(out.Shape() == std::vector<size_t>{2, 2, 2}, "padded Cross Attention preserves Query shape");
    const float expected[] = {6, 8, 6, 8, 5, 7, 5, 7};
    for (size_t i = 0; i < 8; ++i)
        Check(std::abs(out.ReadData<float>()[i] - expected[i]) < 1e-5f, "mean of the real values at every query");
    const auto ones = Tensor::Ones({2, 2, 2});
    const auto gradients = module.BackwardInputs(ones);
    for (size_t i = 10; i < 12; ++i)
        Check(gradients[1].ReadData<float>()[i] == 0 && gradients[2].ReadData<float>()[i] == 0,
              "padded Key and Value receive zero gradients");
    Check(std::abs(gradients[2].ReadData<float>()[8] - 1.0f) < 1e-5f, "the last real Value receives both queries");
    const auto params_grad = module.GetGradients();
    const auto& weight_grad = params_grad.at("W_v");
    for (size_t i = 0; i < 4; ++i)
        Check(std::abs(weight_grad.ReadData<float>()[i] - (i % 2 ? 30.0f : 22.0f)) < 1e-5f,
              "padded values do not enter the projection weight gradient");

    // The values alone would not detect a misplaced mask during backward.
    // Record the small deterministic case for the independent PyTorch check.
    const auto flat = [](const Tensor& x) {
        const auto* p = x.ReadData<float>();
        return std::vector<float>(p, p + x.NumElements());
    };
    json observed{{"out", flat(out)}, {"dq", flat(gradients[0])},
                  {"dk", flat(gradients[1])}, {"dv", flat(gradients[2])}};
    for (const auto& [name, g] : params_grad) observed[name] = flat(g);
    std::cout << "Padded attention gradients " << observed.dump() << std::endl;

    for (const bool both : {true, false}) {
        module.SetSequenceLengthsAt(key, lengths(2));
        if (both) module.SetSequenceLengthsAt(value, lengths(1));
        bool refused = false, stale = false;
        try { module.ForwardInputs(inputs); } catch (const std::invalid_argument&) { refused = true; }
        try { module.BackwardInputs(ones); } catch (const std::runtime_error&) { stale = true; }
        Check(refused && stale, "a bad pair of lengths rejects the forward and invalidates the previous backward");
        const auto full = module.ForwardInputs(inputs);
        Check(full.ReadData<float>()[4] < 0.0f, "a failed forward spends both slots");
    }
    // Keys passed through a stride-2 convolution, Values were already
    // downsampled. Compare the lengths at the attention pins.
    module.SetLengthWindowsAt(key, {{2, 2, 0, 1}});
    module.SetSequenceLengthsAt(key, lengths(4, 6));
    module.SetSequenceLengthsAt(value, lengths(2));
    const auto after_window = module.ForwardInputs(inputs);
    Check(std::abs(after_window.ReadData<float>()[4] - 5.0f) < 1e-5f, "mask uses the Key branch's own windows");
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
    CheckPaddingRoutes();
    CheckPaddedGradients();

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
