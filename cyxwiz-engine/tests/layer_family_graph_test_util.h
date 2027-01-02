#pragma once

// Graphs for the tests that compare what is said about a model with the model
// the builder makes: an example by its path, a chain of layers, and every
// layer type that has parameters.

#include "cross_attention_graph_test_util.h"
#include "example_graph_test_util.h"
#include "paired_speech_graph_test_util.h"

#include "../src/core/graph_compiler.h"

#include <algorithm>
#include <filesystem>
#include <map>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace cyxwiz::test::layer_families {

using T = gui::NodeType;

struct Example {
    std::vector<gui::MLNode> nodes;
    std::vector<gui::NodeLink> links;

    gui::MLNode& Node(const std::string& name) {
        const auto it = std::find_if(nodes.begin(), nodes.end(), [&](const gui::MLNode& n) { return n.name == name; });
        if (it == nodes.end()) throw std::runtime_error("the example has no node '" + name + "'");
        return *it;
    }
};

inline Example Load(const std::string& relative) {
    Example example;
    std::string error;
    const std::filesystem::path path = FindRepoRoot() / "examples" / "cyxgraph" / relative;
    if (!LoadExampleGraph(path, example.nodes, example.links, error)) throw std::runtime_error(relative + ": " + error);
    return example;
}

inline TrainingConfiguration Compile(const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links) {
    return GraphCompiler{}.Compile(nodes, links, /*allow_unloaded_data=*/true);
}

// Data -> the layers -> MSE -> SGD, on a sample of `shape`.
inline TrainingConfiguration Chain(const std::string& shape,
                                   const std::vector<std::pair<T, std::map<std::string, std::string>>>& layers) {
    using cross_attention_graph::Pin;
    paired_graph::Graph g;
    gui::MLNode data;
    data.id = g.next_node++;
    data.type = T::DataInput;
    data.name = "Data";
    data.outputs = {Pin(9001, gui::PinType::Tensor, "Data", false), Pin(9002, gui::PinType::Labels, "Labels", false)};
    data.parameters = {{"dataset_name", "rows"}, {"shape", shape}};
    g.nodes.push_back(data);
    int last = data.id;
    for (const auto& [type, parameters] : layers) {
        const int next = g.Add(type, "Layer " + std::to_string(g.next_node), parameters);
        g.Link(last, next);
        last = next;
    }
    const int loss = g.Add(T::MSELoss, "MSE");
    g.Link(last, loss);
    g.LinkPins(data.id, 9002, loss, g.Node(loss).inputs.at(1).id);
    g.Link(loss, g.Add(T::SGD, "SGD"));
    return Compile(g.nodes, g.links);
}

// Every layer type with parameters, with the settings that change them, each
// graph by name.
inline std::vector<std::pair<std::string, TrainingConfiguration>> LayerFamilies() {
    using Layers = std::vector<std::pair<T, std::map<std::string, std::string>>>;
    const std::string image = "[8, 8, 4]", steps = "[12, 8]";
    const Layers end = {{T::Flatten, {}}, {T::Dense, {{"units", "2"}}}};
    const Layers last_step = {{T::Dense, {{"units", "2"}}}};
    const std::vector<std::tuple<std::string, std::string, Layers, Layers>> graphs = {
        {"convolutions", image,
         {{T::Conv2D, {{"filters", "6"}, {"kernel_size", "3"}, {"padding", "1"}}},
          {T::BatchNorm, {}},
          {T::PReLU, {}},
          {T::DepthwiseConv2D, {{"kernel_size", "3"}, {"padding", "1"}, {"depth_multiplier", "2"}}},
          {T::SqueezeExcitation, {{"reduction", "4"}}},
          {T::ConvTranspose2D, {{"filters", "5"}, {"kernel_size", "2"}, {"stride", "2"}}}}, end},
        {"image norms", image,
         {{T::Conv2D, {{"filters", "6"}, {"kernel_size", "3"}}},
          {T::GroupNorm, {{"num_groups", "3"}}},
          {T::InstanceNorm, {{"affine", "true"}}}}, end},
        {"convolutions without a bias", image,
         {{T::Conv2D, {{"filters", "6"}, {"kernel_size", "3"}, {"use_bias", "false"}}},
          {T::DepthwiseConv2D, {{"kernel_size", "3"}, {"use_bias", "false"}, {"frozen", "true"}}}}, end},
        {"a convolution on rows", "[12]", {{T::Conv1D, {{"filters", "6"}, {"kernel_size", "3"}}}}, end},
        {"a convolution on embedded tokens", "[12]",
         {{T::Embedding, {{"num_embeddings", "20"}, {"embedding_dim", "8"}}},
          {T::Conv1D, {{"filters", "6"}, {"kernel_size", "3"}, {"groups", "2"}}}, {T::BatchNorm, {}}, {T::ReLU, {}}}, end},
        {"a convolution on rows into an LSTM", "[16]",
         {{T::Conv1D, {{"filters", "6"}, {"kernel_size", "3"}}}, {T::ReLU, {}},
          {T::LSTM, {{"hidden_size", "5"}, {"return_sequences", "false"}}}}, last_step},
        {"a pool on rows into a convolution and a GRU", "[16]",
         {{T::MaxPool1D, {{"kernel_size", "2"}, {"stride", "2"}}}, {T::Conv1D, {{"filters", "6"}, {"kernel_size", "3"}}},
          {T::GRU, {{"hidden_size", "5"}, {"return_sequences", "false"}}}}, last_step},
        {"a convolution and its norm on embedded tokens into an LSTM", "[12]",
         {{T::Embedding, {{"num_embeddings", "20"}, {"embedding_dim", "8"}}},
          {T::Conv1D, {{"filters", "6"}, {"kernel_size", "3"}}}, {T::BatchNorm, {}},
          {T::LSTM, {{"hidden_size", "5"}, {"return_sequences", "false"}}}}, last_step},
        {"an LSTM both ways", steps,
         {{T::LSTM, {{"hidden_size", "5"}, {"num_layers", "2"}, {"bidirectional", "true"}, {"return_sequences", "false"}}}}, last_step},
        {"a GRU", steps, {{T::GRU, {{"hidden_size", "5"}, {"num_layers", "2"}, {"return_sequences", "false"}}}}, last_step},
        {"a pool with attention into a cosine layer", steps,
         {{T::GRU, {{"hidden_size", "8"}, {"return_sequences", "true"}}},
          {T::SqueezeExcitation, {{"reduction", "4"}}},
          {T::AttentivePool, {{"attention_size", "3"}}}},
         {{T::CosineDense, {{"classes", "typed"}, {"num_classes", "2"}, {"scale", "12"}}}}},
        {"a pool with attention that reads its own step only", steps,
         {{T::GRU, {{"hidden_size", "8"}, {"return_sequences", "true"}}},
          {T::AttentivePool, {{"attention_size", "3"}, {"context", "false"}}}}, last_step},
        {"an RNN", steps, {{T::RNN, {{"hidden_size", "5"}, {"return_sequences", "false"}}}}, last_step},
        {"an encoder", steps,
         {{T::PositionalEncoding, {{"d_model", "8"}, {"encoding_type", "learned"}, {"max_sequence_length", "12"}}},
          {T::TransformerEncoder, {{"d_model", "8"}, {"num_heads", "2"}, {"dim_feedforward", "16"}}},
          {T::LayerNorm, {}},
          {T::LayerNorm, {{"norm_type", "rms_norm"}}},
          {T::MultiHeadAttention, {{"embed_dim", "8"}, {"num_heads", "2"}}},
          {T::LinearAttention, {{"embed_dim", "8"}, {"num_heads", "2"}}}}, end},
        {"decoders", steps,
         {{T::TransformerDecoder, {{"d_model", "8"}, {"num_heads", "2"}, {"dim_feedforward", "16"}}},
          {T::CyxTransformerDecoder, {{"d_model", "8"}, {"num_heads", "4"}, {"dim_feedforward", "16"}}},
          {T::CyxTransformerDecoder,
           {{"d_model", "8"}, {"num_heads", "4"}, {"num_kv_heads", "2"}, {"dim_feedforward", "16"}, {"norm_type", "rms_norm"},
            {"qk_norm", "true"}, {"norm_first", "true"}, {"sandwich_norm", "true"}, {"ffn_type", "gated"}, {"attention_bias", "false"},
            {"ffn_bias", "false"}, {"repeat", "2"}, {"step_signal", "step_embedding"}}},
          {T::CyxTransformerDecoder,
           {{"d_model", "8"}, {"num_heads", "2"}, {"dim_feedforward", "16"}, {"norm_first", "true"}, {"block_layout", "parallel"}}}}, end},
    };
    std::vector<std::pair<std::string, TrainingConfiguration>> compiled;
    for (const auto& [name, shape, layers, tail] : graphs) {
        Layers all = layers;
        all.insert(all.end(), tail.begin(), tail.end());
        compiled.emplace_back(name, Chain(shape, all));
    }
    return compiled;
}

}  // namespace cyxwiz::test::layer_families
