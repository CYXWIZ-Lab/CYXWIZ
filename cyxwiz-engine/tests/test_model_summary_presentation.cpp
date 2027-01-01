// The Model window's Summary (TOFIX129 D11) against PyTorch: graphs that
// cover the layer kinds a summary gets wrong (valid and same padding,
// strides, depthwise and transposed convolutions, a residual branch, stacked
// bidirectional recurrent layers, attention and a transformer block) are
// compiled and built by the Engine, then every layer's output shape,
// parameters and multiply-adds are compared with the same model in PyTorch
// (fixture from computation_truth/reference/generate_model_summary_fixtures.py).
// The words of the summary (tiles, advice, text and CSV) are checked on the
// MNIST CNN.
#include "../src/core/compiled_node_presentation.h"
#include "../src/core/graph_compiler.h"
#include "../src/core/graph_compiler_dataset_hooks.h"
#include "../src/core/graph_node_factory.h"
#include "../src/core/graph_parameter_count.h"
#include "../src/core/model_builder.h"
#include "../src/core/model_summary_presentation.h"
#include "../src/core/spatial_layer_shapes.h"
#include "../src/gui/loaders/data_loader.h"
#include "computation_truth/test_device_selection.h"
#include "cross_attention_graph_test_util.h"

#include <algorithm>

#include <nlohmann/json.hpp>

#include <cstdlib>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

// Graph-only: no file loaders, so datasets are not read.
namespace cyxwiz::loaders {
DataLoader* GetByCategory(FileCategory) { return nullptr; }
DataLoader* GetByRegisteredDataset(const std::string&) { return nullptr; }
FileCategory FileCategoryFromString(const std::string& text) {
    return text == "image" ? FileCategory::Image : FileCategory::Tabular;
}
}  // namespace cyxwiz::loaders

namespace {

using json = nlohmann::json;

int failures = 0;
int checks = 0;

void Check(bool condition, const std::string& message) {
    ++checks;
    if (!condition) {
        ++failures;
        std::cerr << "FAIL: " << message << "\n";
    }
}

std::string ShapeText(const std::vector<size_t>& shape) { return cyxwiz::FormatCompiledShape(shape); }

// A graph built with the editor's own node factory (registry pins).
struct Graph {
    std::vector<gui::MLNode> nodes;
    std::vector<gui::NodeLink> links;
    int next_node = 1;
    int next_pin = 1;
    int next_link = 1;

    int Add(gui::NodeType type, const std::string& name, std::map<std::string, std::string> parameters = {}) {
        auto node = gui::CreateGraphNode(type, name, next_node, next_pin);
        for (auto& [key, value] : parameters) node.parameters[key] = value;
        nodes.push_back(node);
        return node.id;
    }
    gui::MLNode& Node(int id) {
        for (auto& node : nodes)
            if (node.id == id) return node;
        std::cerr << "no node " << id << "\n";
        std::exit(1);
    }
    int PinOf(int node, bool input, gui::PinType type, int nth) {
        const auto& pins = input ? Node(node).inputs : Node(node).outputs;
        for (const auto& pin : pins)
            if (pin.type == type && nth-- == 0) return pin.id;
        std::cerr << Node(node).name << ": no " << (input ? "input" : "output") << " pin of type "
                  << static_cast<int>(type) << "\n";
        std::exit(1);
    }
    void Connect(int from, int to, gui::PinType type = gui::PinType::Tensor, int to_nth = 0,
                 gui::PinType to_type = gui::PinType::Tensor) {
        gui::NodeLink link;
        link.id = next_link++;
        link.from_node = from;
        link.from_pin = PinOf(from, false, type, 0);
        link.to_node = to;
        link.to_pin = PinOf(to, true, type == gui::PinType::Tensor ? to_type : type, to_nth);
        links.push_back(link);
    }
    // data -> split -> loader; returns the loader (the layers read its Data output).
    int Data(const std::string& category, const std::string& shape) {
        const int data = Add(gui::NodeType::DataInput, "Data",
                             {{"dataset_name", "summary_rows"}, {"file_category", category}, {"shape", shape},
                              {"label_column", "label"}, {"data_loaded", "true"}});
        const int split = Add(gui::NodeType::DataSplit, "Split");
        const int loader = Add(gui::NodeType::DataLoader, "Loader", {{"batch_size", "64"}});
        Connect(data, split, gui::PinType::Dataset);
        Connect(split, loader, gui::PinType::Dataset);
        return loader;
    }
    // A chain of layers after `from`; returns the last.
    int Chain(int from, const std::vector<int>& layers) {
        for (int layer : layers) {
            Connect(from, layer);
            from = layer;
        }
        return from;
    }
    void Finish(int loader, int last) {
        const int loss = Add(gui::NodeType::CrossEntropyLoss, "Loss");
        const int adam = Add(gui::NodeType::Adam, "Adam");
        Connect(last, loss);
        Connect(loader, loss, gui::PinType::Labels);
        Connect(loss, adam, gui::PinType::Loss);
    }
};

using Builder = std::function<Graph()>;

Graph MnistCnn() {
    Graph g;
    const int loader = g.Data("tabular", "[28, 28, 1]");
    const int last = g.Chain(loader, {
        g.Add(gui::NodeType::Conv2D, "Conv2D 32", {{"filters", "32"}, {"kernel_size", "3"}, {"padding", "valid"}}),
        g.Add(gui::NodeType::ReLU, "ReLU 1"),
        g.Add(gui::NodeType::MaxPool2D, "MaxPool 1", {{"pool_size", "2"}, {"stride", "2"}}),
        g.Add(gui::NodeType::Conv2D, "Conv2D 64", {{"filters", "64"}, {"kernel_size", "3"}, {"padding", "valid"}}),
        g.Add(gui::NodeType::ReLU, "ReLU 2"),
        g.Add(gui::NodeType::MaxPool2D, "MaxPool 2", {{"pool_size", "2"}, {"stride", "2"}}),
        g.Add(gui::NodeType::Flatten, "Flatten"),
        g.Add(gui::NodeType::Dense, "Dense 128", {{"units", "128"}}),
        g.Add(gui::NodeType::ReLU, "ReLU 3"),
        g.Add(gui::NodeType::Dropout, "Dropout", {{"rate", "0.5"}}),
        g.Add(gui::NodeType::Dense, "Dense 10", {{"units", "10"}}),
    });
    g.Finish(loader, last);
    return g;
}

// MNIST as a CSV: 784 pixel columns reshaped to 28 x 28 x 1 before the CNN.
Graph MnistRows(const std::string& width = "[784]") {
    Graph g;
    const int loader = g.Data("tabular", width);
    const int last = g.Chain(loader, {
        g.Add(gui::NodeType::Reshape, "Image 28 x 28", {{"shape", "28,28,1"}}),
        g.Add(gui::NodeType::Conv2D, "Conv2D 32", {{"filters", "32"}, {"kernel_size", "3"}, {"padding", "valid"}}),
        g.Add(gui::NodeType::ReLU, "ReLU 1"),
        g.Add(gui::NodeType::MaxPool2D, "MaxPool 1", {{"pool_size", "2"}, {"stride", "2"}}),
        g.Add(gui::NodeType::Flatten, "Flatten"),
        g.Add(gui::NodeType::Dense, "Dense 10", {{"units", "10"}}),
    });
    g.Finish(loader, last);
    return g;
}

Graph ImageMix() {
    Graph g;
    const int loader = g.Data("tabular", "[32, 32, 3]");
    const int last = g.Chain(loader, {
        g.Add(gui::NodeType::Conv2D, "Conv same", {{"filters", "16"}, {"kernel_size", "3"}, {"padding", "same"}}),
        g.Add(gui::NodeType::BatchNorm, "BatchNorm"),
        g.Add(gui::NodeType::ReLU, "ReLU"),
        g.Add(gui::NodeType::DepthwiseConv2D, "Depthwise s2",
              {{"kernel_size", "3"}, {"stride", "2"}, {"padding", "same"}, {"depth_multiplier", "2"}}),
        g.Add(gui::NodeType::Conv2D, "Pointwise", {{"filters", "8"}, {"kernel_size", "1"}, {"padding", "valid"}}),
        g.Add(gui::NodeType::ConvTranspose2D, "Up",
              {{"out_channels", "4"}, {"kernel_size", "2"}, {"stride", "2"}, {"padding", "0"}, {"output_padding", "0"}}),
        g.Add(gui::NodeType::GlobalAvgPool, "Global pool"),
        g.Add(gui::NodeType::Dense, "Head", {{"units", "3"}}),
    });
    g.Finish(loader, last);
    return g;
}

// Squeeze-Excitation (torchvision.ops.SqueezeExcitation(16, 4)): its two
// gate layers are counted, the pooling and the scaling are not.
Graph SeBlock() {
    Graph g;
    const int loader = g.Data("tabular", "[8, 8, 3]");
    const int last = g.Chain(loader, {
        g.Add(gui::NodeType::Conv2D, "Conv same", {{"filters", "16"}, {"kernel_size", "3"}, {"padding", "same"}}),
        g.Add(gui::NodeType::SqueezeExcitation, "SE", {{"width_mode", "exact"}, {"squeeze_channels", "4"}}),
        g.Add(gui::NodeType::GlobalAvgPool, "Global pool"),
        g.Add(gui::NodeType::Dense, "Head", {{"units", "3"}}),
    });
    g.Finish(loader, last);
    return g;
}

Graph Residual() {
    Graph g;
    const int loader = g.Data("tabular", "[8]");
    const int a = g.Add(gui::NodeType::Dense, "Dense a", {{"units", "6"}});
    const int b = g.Add(gui::NodeType::Dense, "Dense b", {{"units", "6"}});
    const int add = g.Add(gui::NodeType::Add, "Add");
    const int head = g.Add(gui::NodeType::Dense, "Head", {{"units", "3"}});
    g.Connect(loader, a);
    g.Connect(loader, b);
    g.Connect(a, add, gui::PinType::Tensor, 0);
    g.Connect(b, add, gui::PinType::Tensor, 1);
    g.Connect(add, head);
    g.Finish(loader, head);
    return g;
}

Graph Recurrent() {
    Graph g;
    const int loader = g.Data("tabular", "[20]");
    const int last = g.Chain(loader, {
        g.Add(gui::NodeType::Embedding, "Embedding", {{"num_embeddings", "1000"}, {"embedding_dim", "32"}}),
        g.Add(gui::NodeType::LSTM, "LSTM",
              {{"hidden_size", "24"}, {"num_layers", "2"}, {"bidirectional", "true"}, {"return_sequences", "true"}}),
        g.Add(gui::NodeType::GRU, "GRU", {{"hidden_size", "16"}, {"return_sequences", "true"}}),
        // "Tanh" as a pattern spelled it: the compile check and ModelBuilder read it alike.
        g.Add(gui::NodeType::RNN, "RNN", {{"hidden_size", "12"}, {"return_sequences", "false"}, {"nonlinearity", "Tanh"}}),
        g.Add(gui::NodeType::Dense, "Head", {{"units", "5"}}),
    });
    g.Finish(loader, last);
    return g;
}

Graph Attention() {
    Graph g;
    const int loader = g.Data("tabular", "[16]");
    const int last = g.Chain(loader, {
        g.Add(gui::NodeType::Embedding, "Embedding", {{"num_embeddings", "500"}, {"embedding_dim", "32"}}),
        g.Add(gui::NodeType::MultiHeadAttention, "Attention", {{"embed_dim", "32"}, {"num_heads", "4"}, {"dropout", "0"}}),
        g.Add(gui::NodeType::TransformerEncoder, "Encoder",
              {{"d_model", "32"}, {"num_heads", "4"}, {"dim_feedforward", "64"}, {"dropout", "0"}}),
        g.Add(gui::NodeType::Flatten, "Flatten"),
        g.Add(gui::NodeType::Dense, "Head", {{"units", "2"}}),
    });
    g.Finish(loader, last);
    return g;
}

struct Compiled {
    cyxwiz::TrainingConfiguration config;
    std::map<size_t, long long> parameters;
    bool built = false;
};

Compiled CompileAndCount(const std::string& name, const Graph& graph) {
    Compiled out;
    out.config = cyxwiz::GraphCompiler{}.Compile(graph.nodes, graph.links, true);
    for (const auto& issue : out.config.issues) {
        if (issue.level == cyxwiz::IssueLevel::Error)
            std::cerr << "  " << name << " issue: " << issue.node_name << ": " << issue.message << "\n";
    }
    Check(out.config.is_valid, name + ": the graph compiles");
    auto built = cyxwiz::BuildExecutableFromConfig(out.config);
    Check(built.ok(), name + ": the model builds: " + built.error_message);
    if (!built.ok()) return out;
    std::vector<std::pair<std::string, long long>> named;
    for (const auto& [param, tensor] : built.model->GetParameters())
        named.emplace_back(param, static_cast<long long>(tensor.NumElements()));
    out.parameters = cyxwiz::CountParametersPerLayer(named, cyxwiz::CompiledLayerOfModule(built.module_provenance));
    out.built = true;
    return out;
}

cyxwiz::ModelSummary Summarize(const Compiled& compiled) {
    cyxwiz::ModelSummaryInputs inputs;
    inputs.state = compiled.config.is_valid ? cyxwiz::LiveCompileState::Compiled : cyxwiz::LiveCompileState::Failed;
    inputs.config = &compiled.config;
    inputs.layer_parameters = compiled.parameters;
    inputs.parameters_counted = compiled.built;
    for (const auto& layer : compiled.config.layers) inputs.type_labels[layer.node_id] = layer.name;
    return cyxwiz::BuildModelSummary(inputs);
}

void CheckAgainstTorch(const std::string& name, const Builder& build, const json& truth, bool print) {
    const Compiled compiled = CompileAndCount(name, build());
    const auto summary = Summarize(compiled);
    if (print) {
        std::cout << "== " << name << "\n";
        for (const auto& row : summary.rows)
            std::cout << "  " << row.name << " " << row.output << " params " << row.parameters << " macs "
                      << row.multiply_adds.value << (row.multiply_adds.counted ? "" : " (not counted)") << "\n";
    }
    if (truth.is_null()) return;
    std::map<std::string, const cyxwiz::ModelSummaryRow*> by_name;
    for (const auto& row : summary.rows) by_name[row.name] = &row;
    for (const auto& layer : truth.at("layers")) {
        const std::string layer_name = layer.at("name");
        const auto found = by_name.find(layer_name);
        Check(found != by_name.end(), name + ": the summary has a row for " + layer_name);
        if (found == by_name.end()) continue;
        const auto& row = *found->second;
        const auto shape = layer.at("output").get<std::vector<size_t>>();
        Check(row.output_shape == shape,
              name + " / " + layer_name + ": output " + row.output + ", PyTorch " + ShapeText(shape));
        const long long params = layer.at("parameters");
        Check(row.parameters_known && row.parameters == params,
              name + " / " + layer_name + ": parameters " + std::to_string(row.parameters) + ", PyTorch " +
                  std::to_string(params));
        const long long macs = layer.at("multiply_adds");
        Check(row.multiply_adds.counted && row.multiply_adds.value == macs,
              name + " / " + layer_name + ": multiply-adds " + std::to_string(row.multiply_adds.value) +
                  ", PyTorch " + std::to_string(macs) + " (" + row.multiply_adds.formula + ")");
    }
    const long long params = truth.at("parameters");
    const long long macs = truth.at("multiply_adds");
    Check(summary.parameters == params, name + ": total parameters " + std::to_string(summary.parameters) +
                                            ", PyTorch " + std::to_string(params));
    Check(summary.multiply_adds == macs, name + ": total multiply-adds " + std::to_string(summary.multiply_adds) +
                                             ", PyTorch " + std::to_string(macs));
    Check(summary.uncounted_layers == 0, name + ": every layer's multiply-adds are counted");
}

// The Length Regulator's alignment matmul is counted (frames x characters x
// width a sample), not taken for an element-wise layer; a Monotonic
// Alignment's score depends on the recordings' frames, so it is not counted.
void CheckSpeechLayerCosts() {
    cyxwiz::CompiledLayer regulator;
    regulator.type = gui::NodeType::LengthRegulator;
    regulator.input_shape = {12, 64};
    regulator.output_shape = {80, 64};
    const auto cost = cyxwiz::CountLayerMultiplyAdds(regulator);
    Check(cost.counted && cost.value == 80LL * 12 * 64,
          "Length Regulator: frames x characters x width multiply-adds: " + std::to_string(cost.value) + " (" +
              cost.formula + ")");
    cyxwiz::CompiledLayer aligner;
    aligner.type = gui::NodeType::MonotonicAlignment;
    aligner.input_shape = {12, 80};
    aligner.output_shape = {12};
    const auto aligned = cyxwiz::CountLayerMultiplyAdds(aligner);
    Check(!aligned.counted && aligned.formula.find("recordings' frames") != std::string::npos,
          "Monotonic Alignment: not counted, the recordings' frames named: " + aligned.formula);
}

void CheckCrossAttentionCost() {
    // The three inputs are linked in reverse pin order. Two query vectors
    // and three each of K and V give 160 projection and 48 attention MACs.
    const auto graph = cyxwiz::test::cross_attention_graph::CrossAttentionGraph({8, 4}, {2, 3}, 4, 2, 3, true);
    auto config = cyxwiz::GraphCompiler{}.Compile(graph.nodes, graph.links, true);
    const auto cross = std::find_if(config.layers.begin(), config.layers.end(),
                                    [](const auto& layer) { return layer.type == gui::NodeType::CrossAttention; });
    Check(config.is_valid && cross != config.layers.end(), "compile the rectangular attention graph");
    if (cross == config.layers.end()) return;
    const auto cost = cyxwiz::CountLayerMultiplyAdds(*cross, config);
    Check(cost.counted && cost.value == 208, "rectangular cross-attention counts projections and scores");
    cyxwiz::ModelSummaryInputs inputs;
    inputs.config = &config;
    inputs.state = cyxwiz::LiveCompileState::Compiled;
    const auto summary = cyxwiz::BuildModelSummary(inputs);
    Check(summary.HasMultiplyAdds() && summary.multiply_adds == 208 + 2 * 4 * 3 &&
              summary.uncounted_layers == 0, "the summary includes cross attention and the dense head");
    if constexpr (sizeof(size_t) >= 8) {
        const auto queries = cross->input_shape[0];
        cross->input_shape[0] = (std::numeric_limits<size_t>::max)() / 4;
        const auto too_large = cyxwiz::CountLayerMultiplyAdds(*cross, config);
        Check(!too_large.counted && too_large.formula == cyxwiz::kMultiplyAddsOutOfRange,
              "cross-attention projections cannot wrap a signed cost");
        cross->input_shape[0] = queries;
    }
    // Change only the Value pin, leaving the Key and Query unchanged.
    const auto node = std::find_if(config.graph_plan.nodes.begin(), config.graph_plan.nodes.end(),
                                   [&](const auto& n) { return n.node_id == cross->node_id; });
    if (node == config.graph_plan.nodes.end() || node->input_pin_ids.size() != 3) {
        Check(false, "cross attention should have three input pins");
        return;
    }
    for (const auto& edge : config.graph_plan.edges) {
        if (edge.to_node_id == node->node_id && edge.to_pin_id == node->input_pin_ids[2])
            config.output_pin_shapes.at(edge.from_pin_id)[0] = 4;
    }
    Check(!cyxwiz::CountLayerMultiplyAdds(*cross, config).counted,
          "incompatible Key and Value lengths cannot produce a plausible MAC count");
    config.output_pin_shapes.clear();
    Check(!cyxwiz::CountLayerMultiplyAdds(*cross, config).counted &&
              !cyxwiz::CountLayerMultiplyAdds(*cross).counted, "missing keys do not imply self-attention");
}

void CheckCostBounds() {
    if constexpr (sizeof(size_t) < 8) return;
    const size_t wide = uint64_t{1} << 32;
    cyxwiz::LayerCostInput dense;
    dense.kind = cyxwiz::LayerCostKind::Dense;
    dense.input = dense.output = {wide};
    const auto overflow = cyxwiz::CountMultiplyAdds(dense);
    Check(!overflow.counted, "2^64 multiply-adds incorrectly counted as " + std::to_string(overflow.value));

    cyxwiz::TrainingConfiguration config;
    config.is_valid = true;
    config.input_shape = {uint64_t{1} << 62};
    config.layers.resize(1);
    config.layers[0].type = gui::NodeType::ReLU;
    config.layers[0].output_shape = {1};
    cyxwiz::ModelSummaryInputs inputs;
    inputs.state = cyxwiz::LiveCompileState::Compiled;
    inputs.config = &config;
    inputs.batch = 1;
    const auto activation = cyxwiz::BuildModelSummary(inputs);
    Check(activation.activations_text == "-", "2^64 activation bytes incorrectly displayed as " +
                                                activation.activations_text);

    Check(overflow.formula == cyxwiz::kMultiplyAddsOutOfRange, "distinguish overflow from an unknown cost");
    Check(!activation.HasActivationBytesPerSample() && !activation.rows.front().HasActivationBytes() &&
              cyxwiz::ModelSummaryCsv(activation).find("18446744073709551615") == std::string::npos,
          "CSV and summary hide an unrepresentable activation");
    config.input_shape = {uint64_t{1} << 62, 4, 0};
    const auto empty = cyxwiz::BuildModelSummary(inputs);
    Check(empty.rows.front().activation_bytes == 0 && empty.activation_bytes_per_sample == 4,
          "a zero extent makes the whole tensor empty");
    config.input_shape = config.layers[0].output_shape = {uint64_t{1} << 61};
    const auto sum = cyxwiz::BuildModelSummary(inputs);
    Check(sum.rows.front().HasActivationBytes() && sum.rows.back().HasActivationBytes() &&
              !sum.HasActivationBytesPerSample(), "sum of representable activations exceeds uint64");
    config.layers[0].output_shape = {0};
    inputs.batch = 2;
    const auto batch = cyxwiz::BuildModelSummary(inputs);
    Check(batch.activation_bytes_per_sample == (uint64_t{1} << 63) && batch.activations_text == "-",
          "batch overflow preserves the per-sample count");

    auto& layer = config.layers[0];
    layer.type = gui::NodeType::Dense;
    config.input_shape = layer.input_shape = layer.output_shape = {wide / 2};
    const auto large = cyxwiz::BuildModelSummary(inputs);
    Check(large.multiply_adds == (1LL << 62) && large.multiply_adds_note.find("9223372036.85 G") != std::string::npos,
          "twice the MAC count can exceed the signed range");
    config.layers.push_back(layer);
    const auto total = cyxwiz::BuildModelSummary(inputs);
    Check(!total.HasMultiplyAdds() && total.rows.back().share == 0.0 &&
              cyxwiz::ModelSummaryText(total).find("Multiply-adds a sample: -") != std::string::npos,
          "overflow of the total must not show a partial count or shares");

    cyxwiz::LayerCostInput cost;
    cost.kind = cyxwiz::LayerCostKind::RNN;
    cost.input = {1, 1};
    cost.hidden = 3000000000LL;
    Check(cyxwiz::CountMultiplyAdds(cost).value == 9000000003000000000LL,
          "a single layer does not pay for unreachable stacked recurrent layers");
    cost.stacked = 2;
    Check(!cyxwiz::CountMultiplyAdds(cost).counted, "stacked recurrent cost overflow");
    cost.kind = cyxwiz::LayerCostKind::Attention;
    cost.input = {3, 8};
    cost.heads = 4;
    cost.kv_heads = 2;
    Check(cyxwiz::CountMultiplyAdds(cost).value == 720, "grouped attention counts reduced K/V projections");
    cost.kind = cyxwiz::LayerCostKind::Conv3D;
    cost.input = cost.output = {1, 1, 1, 1};
    cost.kernel = 1LL << 21;
    Check(!cyxwiz::CountMultiplyAdds(cost).counted, "kernel cube exceeds signed range");

    const auto depthwise = gui::NodeType::DepthwiseConv2D;
    const cyxwiz::spatial::Params params{{"depth_multiplier", "2"}};
    Check(cyxwiz::spatial::ResolveGeometry(depthwise, params, (1ULL << 30) - 1).channels_out == 2147483646,
          "depth multiplier near the signed limit");
    try {
        cyxwiz::spatial::ResolveGeometry(depthwise, params, 1ULL << 30);
        Check(false, "depth multiplier exceeding int32 must fail");
    } catch (const std::invalid_argument& e) {
        Check(std::string(e.what()).find("depthwise output channels") != std::string::npos, e.what());
    }
}

void CheckParameterBounds() {
    // No weights are allocated. Shapes and per-layer counts are the metadata
    // the live compiler supplies to the summary.
    const size_t side = size_t{1} << 31;
    const long long large = 1LL << 62;
    Check(cyxwiz::GraphParameterCount({}) == 1 && cyxwiz::GraphParameterCount({side, side}) == large &&
              cyxwiz::GraphParameterCount({side, side, 4, 0}) == 0,
          "scalar, large and empty parameter tensors");
    for (size_t factor : {2, 4}) {
        bool refused = false;
        try {
            cyxwiz::GraphParameterCount({side, side, factor});
        } catch (const std::overflow_error&) {
            refused = true;
        }
        Check(refused, "an overflowing parameter shape cannot reach the signed graph count");
    }

    cyxwiz::TrainingConfiguration config;
    config.is_valid = true;
    config.layers.resize(2);
    for (auto& layer : config.layers) layer.type = gui::NodeType::Embedding;
    cyxwiz::ModelSummaryInputs inputs;
    inputs.state = cyxwiz::LiveCompileState::Compiled;
    inputs.config = &config;
    inputs.parameters_counted = true;
    inputs.layer_parameters = {{0, large - 1}, {1, 1}};
    const auto bytes = cyxwiz::BuildModelSummary(inputs);
    Check(bytes.parameters_known && bytes.parameters == large && bytes.weights_text == "-" &&
              bytes.weights_note.find("out of range") != std::string::npos &&
              bytes.weights_note.find(cyxwiz::FormatCompiledBytes(1ULL << 63)) != std::string::npos,
          "the count and float16 estimate survive an overflowing float32 byte estimate");
    inputs.layer_parameters = {{0, (std::numeric_limits<long long>::max)()}, {1, 1}};
    const auto sum = cyxwiz::BuildModelSummary(inputs);
    Check(!sum.parameters_known && sum.parameters_text == "-" && sum.weights_text == "-" &&
              sum.rows.back().parameters_known && sum.rows.back().parameters == 1 &&
              cyxwiz::ModelSummaryText(sum).find("Parameter count out of range") != std::string::npos,
          "an overflowing total keeps valid rows and suppresses both aggregate tiles");
    inputs.layer_parameters = {{0, 2}, {1, -1}};
    const auto invalid = cyxwiz::BuildModelSummary(inputs);
    Check(!invalid.parameters_known && !invalid.rows.back().parameters_known,
          "an invalid layer count cannot be subtracted from another layer");
}

void CheckWords() {
    const Compiled compiled = CompileAndCount("mnist_cnn", MnistCnn());
    const auto summary = Summarize(compiled);
    Check(summary.has_model && summary.kind == cyxwiz::CompiledStatusKind::Ok, "the MNIST CNN summary is shown");
    Check(summary.parameters_text == "225,034", "parameters tile: " + summary.parameters_text);
    Check(summary.multiply_adds_text == "2.63 M", "multiply-adds tile: " + summary.multiply_adds_text);
    Check(summary.multiply_adds_note == "5.26 M FLOPs (2 per multiply-add)", "FLOPs line: " + summary.multiply_adds_note);
    Check(summary.weights_text == "879.0 KB" && summary.weights_note == "float32; 439.5 KB as float16",
          "weights tile: " + summary.weights_text + " / " + summary.weights_note);
    // Input 784 + every layer's output, float32, batch 64.
    const unsigned long long per_sample = (784ULL + 21632 * 2 + 5408 + 7744 * 2 + 1600 * 2 + 128 * 3 + 10) * 4;
    Check(summary.activation_bytes_per_sample == per_sample,
          "activations a sample: " + std::to_string(summary.activation_bytes_per_sample));
    Check(summary.batch == 64 && summary.activations_text == cyxwiz::FormatCompiledBytes(per_sample * 64),
          "activations at batch 64: " + summary.activations_text);
    Check(summary.rows.size() == 12 && summary.rows[0].name == "Data" && summary.rows[0].output == "[28, 28, 1]",
          "the data row comes first");
    Check(summary.advice.size() == 2, "two advice cards");
    if (summary.advice.size() == 2) {
        Check(summary.advice[0].title == "Conv2D 64 does 85 % of the work", "advice: " + summary.advice[0].title);
        Check(summary.advice[1].title == "Dense 128 holds 91 % of the parameters", "advice: " + summary.advice[1].title);
    }
    const auto* conv = &summary.rows[4];
    Check(conv->name == "Conv2D 64" &&
              conv->how == "[13, 13, 32] in, [11, 11, 64] out. Parameters 18,496. Multiply-adds 11·11·64 · 3·3·32 = 2,230,272.",
          "Conv2D 64 explained: " + conv->how);
    const std::string text = cyxwiz::ModelSummaryText(summary);
    Check(text.find("Conv2D 64") != std::string::npos && text.find("2,230,272") != std::string::npos &&
              text.find("Parameters: 225,034") != std::string::npos,
          "copy as text names the layers and totals");
    const std::string csv = cyxwiz::ModelSummaryCsv(summary);
    Check(csv.rfind("index,layer,type,output_shape,parameters,multiply_adds,activation_bytes\n", 0) == 0 &&
              csv.find("5,\"Conv2D 64\",\"Conv2D 64\",\"[11, 11, 64]\",18496,2230272,30976\n") != std::string::npos,
          "CSV rows");

    // Before the first compile, and while the parameters are counted.
    cyxwiz::ModelSummaryInputs none;
    const auto empty = cyxwiz::BuildModelSummary(none);
    Check(!empty.has_model && !empty.empty_text.empty(), "no compile: an empty state that says what to do");
    cyxwiz::ModelSummaryInputs counting;
    counting.state = cyxwiz::LiveCompileState::Compiled;
    counting.config = &compiled.config;
    counting.parameters_counting = true;
    const auto pending = cyxwiz::BuildModelSummary(counting);
    Check(pending.has_model && pending.parameters_text == "counting..." && pending.multiply_adds_text == "2.63 M",
          "multiply-adds show while the parameters are still counted");
}

}  // namespace

int main(int argc, char** argv) {
    Check(cyxwiz::test::SelectTestDeviceFromEnvironment(), "requested test device");
    cyxwiz::GraphCompilerDatasetHooks hooks;
    hooks.preprocessing_domain = [](const std::string& category) -> std::optional<cyxwiz::PreprocessingDomain> {
        if (category == "image") return cyxwiz::PreprocessingDomain::Image;
        return std::nullopt;
    };
    hooks.labels_from_structure = [](const std::string& category) -> std::optional<bool> {
        if (category == "image") return true;
        return std::nullopt;
    };
    hooks.is_dataset_registered = [](const std::string&) { return false; };
    cyxwiz::SetGraphCompilerDatasetHooks(hooks);

    const bool print = argc > 1 && std::string(argv[1]) == "--print";
    json fixture;
    std::ifstream file(CYXWIZ_MODEL_SUMMARY_FIXTURE);
    Check(file.good(), "the PyTorch fixture opens");
    if (file.good()) file >> fixture;
    const std::vector<std::pair<std::string, Builder>> cases = {
        {"mnist_cnn", MnistCnn}, {"image_mix", ImageMix}, {"residual", Residual},
        {"recurrent", Recurrent}, {"attention", Attention}, {"se_block", SeBlock}};
    // MNIST from a CSV: the leading Reshape reads each row as a 28 x 28 x 1
    // image (it is the data's shape), so the CNN builds.
    {
        const Compiled rows = CompileAndCount("mnist_rows", MnistRows());
        const auto summary = Summarize(rows);
        Check(rows.built && rows.config.input_shape == std::vector<size_t>({28, 28, 1}) &&
                  !summary.rows.empty() && summary.rows[0].output == "[28, 28, 1]" && summary.rows[1].name == "Conv2D 32" &&
                  summary.rows[1].parameters == 320,
              "a Reshape of 784 columns to 28 x 28 x 1 opens the CNN");
        bool said = false;
        for (const auto& issue : rows.config.issues)
            said = said || issue.message.find("reads each row of 784 values as a [28, 28, 1] image") != std::string::npos;
        Check(said, "the compile says how it reads the rows");
        // Before the data is loaded (no width yet) the graph still compiles,
        // as a Dense-first one does; a width that is not 28 x 28 is refused.
        const auto unloaded = cyxwiz::GraphCompiler{}.Compile(MnistRows("").nodes, MnistRows("").links, true);
        Check(unloaded.is_valid && unloaded.input_shape == std::vector<size_t>({28, 28, 1}) && unloaded.input_size == 784,
              "the CNN compiles before its rows are loaded");
        const auto narrow = cyxwiz::GraphCompiler{}.Compile(MnistRows("[700]").nodes, MnistRows("[700]").links, true);
        Check(!narrow.is_valid, "700 columns cannot be read as 28 x 28 x 1");
    }
    // A convolution after a Dense is refused at compile, not at Train.
    {
        Graph g;
        const int loader = g.Data("tabular", "[784]");
        const int last = g.Chain(loader, {g.Add(gui::NodeType::Dense, "Dense 784", {{"units", "784"}}),
                                          g.Add(gui::NodeType::Reshape, "Image", {{"shape", "28,28,1"}}),
                                          g.Add(gui::NodeType::Conv2D, "Late conv", {{"filters", "4"}, {"kernel_size", "3"}}),
                                          g.Add(gui::NodeType::Flatten, "Flatten"), g.Add(gui::NodeType::Dense, "Head", {{"units", "10"}})});
        g.Finish(loader, last);
        const auto config = cyxwiz::GraphCompiler{}.Compile(g.nodes, g.links, true);
        bool refused = false;
        for (const auto& issue : config.issues)
            refused = refused || (issue.level == cyxwiz::IssueLevel::Error && issue.message.find("Late conv needs image-shaped rows") == 0);
        Check(!config.is_valid && refused, "a convolution after a Dense is refused with the reason");
    }
    for (const auto& [name, build] : cases) {
        const json truth = fixture.contains(name) ? fixture.at(name) : json();
        Check(!truth.is_null() || print, name + ": PyTorch truth present");
        CheckAgainstTorch(name, build, truth, print);
    }
    CheckWords();
    CheckCrossAttentionCost();
    CheckCostBounds();
    CheckParameterBounds();
    CheckSpeechLayerCosts();

    if (failures > 0) {
        std::cerr << failures << " of " << checks << " checks failed\n";
        return 1;
    }
    std::cout << "model summary: " << checks << " checks passed against PyTorch\n";
    return 0;
}
