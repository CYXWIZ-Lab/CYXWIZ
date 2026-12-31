#pragma once

// The Cross Attention graph the tests compile and train: Data (1) -> Split (2)
// [-> Split (3)] -> Cross Attention (5) -> Flatten (6) -> Dense (7) -> MSE (9)
// -> SGD (10).

#include "../src/core/graph_node_factory.h"

#include <stdexcept>
#include <string>
#include <vector>

namespace cyxwiz::test::cross_attention_graph {

struct Graph {
    std::vector<::gui::MLNode> nodes;
    std::vector<::gui::NodeLink> links;
};

inline ::gui::NodePin Pin(int id, ::gui::PinType type, const std::string& name, bool is_input) {
    ::gui::NodePin pin;
    pin.id = id;
    pin.type = type;
    pin.name = name;
    pin.is_input = is_input;
    return pin;
}

// A node from the node factory (its pins and defaults are the contract); pins
// renumbered: inputs id*100+1.., outputs id*100+11..
inline ::gui::MLNode FactoryNode(::gui::NodeType type, int id, const std::string& name) {
    int next_node_id = id, next_pin_id = 0;
    auto node = ::gui::CreateGraphNode(type, name, next_node_id, next_pin_id);
    node.id = id;
    for (size_t i = 0; i < node.inputs.size(); ++i) node.inputs[i].id = id * 100 + 1 + static_cast<int>(i);
    for (size_t i = 0; i < node.outputs.size(); ++i) node.outputs[i].id = id * 100 + 11 + static_cast<int>(i);
    return node;
}

inline ::gui::NodeLink Link(int from_node, int from_output, int to_node, int to_input) {
    static int next_id = 1;
    ::gui::NodeLink link;
    link.id = next_id++;
    link.from_node = from_node;
    link.from_pin = from_node * 100 + 11 + from_output;
    link.to_node = to_node;
    link.to_pin = to_node * 100 + 1 + to_input;
    return link;
}

// `sample` is [steps, features]; `splits` the first Split's part (the Query's
// steps) and, with separate Key and Value, the second's.
inline Graph CrossAttentionGraph(const std::vector<size_t>& sample, const std::vector<int>& splits, int embed_dim,
                                 int num_heads, size_t units, bool kv_separate) {
    Graph g;
    ::gui::MLNode data;
    data.id = 1;
    data.type = ::gui::NodeType::DataInput;
    data.name = "Sequences";
    data.outputs = {Pin(111, ::gui::PinType::Tensor, "Data", false), Pin(112, ::gui::PinType::Labels, "Labels", false)};
    data.parameters = {{"dataset_name", "sequence_rows"},
                       {"shape", "[" + std::to_string(sample[0]) + ", " + std::to_string(sample[1]) + "]"}};
    ::gui::MLNode loss;
    loss.id = 9;
    loss.type = ::gui::NodeType::MSELoss;
    loss.name = "MSE";
    loss.inputs = {Pin(901, ::gui::PinType::Tensor, "Predictions", true), Pin(902, ::gui::PinType::Labels, "Targets", true)};
    loss.outputs = {Pin(911, ::gui::PinType::Loss, "Loss", false)};
    ::gui::MLNode sgd;
    sgd.id = 10;
    sgd.type = ::gui::NodeType::SGD;
    sgd.name = "SGD";
    sgd.inputs = {Pin(1001, ::gui::PinType::Loss, "Loss", true)};

    auto split = FactoryNode(::gui::NodeType::Split, 2, "Split");
    split.parameters["split_size"] = std::to_string(splits[0]);
    split.parameters["dim"] = "1";

    auto attention = FactoryNode(::gui::NodeType::CrossAttention, 5, "Cross Attention");
    if (attention.inputs.size() != 3 || attention.inputs[0].name != "Query" || attention.inputs[1].name != "Key" ||
        attention.inputs[2].name != "Value" || attention.outputs.size() != 1)
        throw std::runtime_error("Cross Attention should have Query, Key, Value in and Output out");
    attention.parameters["embed_dim"] = std::to_string(embed_dim);
    attention.parameters["num_heads"] = std::to_string(num_heads);

    ::gui::MLNode flatten;
    flatten.id = 6;
    flatten.type = ::gui::NodeType::Flatten;
    flatten.name = "Flatten";
    flatten.inputs = {Pin(601, ::gui::PinType::Tensor, "Input", true)};
    flatten.outputs = {Pin(611, ::gui::PinType::Tensor, "Output", false)};
    ::gui::MLNode dense;
    dense.id = 7;
    dense.type = ::gui::NodeType::Dense;
    dense.name = "Head";
    dense.inputs = {Pin(701, ::gui::PinType::Tensor, "Input", true)};
    dense.outputs = {Pin(711, ::gui::PinType::Tensor, "Output", false)};
    dense.parameters = {{"units", std::to_string(units)}};

    g.nodes = {data, split, attention, flatten, dense, loss, sgd};
    g.links = {Link(1, 0, 2, 0)};
    // Value, Key, Query: the runtime must route by pin, not by link order.
    if (kv_separate) {
        auto rest = FactoryNode(::gui::NodeType::Split, 3, "Split K / V");
        rest.parameters["split_size"] = std::to_string(splits[1]);
        rest.parameters["dim"] = "1";
        g.nodes.push_back(rest);
        g.links.push_back(Link(2, 1, 3, 0));
        g.links.push_back(Link(3, 1, 5, 2));
        g.links.push_back(Link(3, 0, 5, 1));
    } else {
        g.links.push_back(Link(2, 1, 5, 2));
        g.links.push_back(Link(2, 1, 5, 1));
    }
    g.links.push_back(Link(2, 0, 5, 0));
    g.links.push_back(Link(5, 0, 6, 0));
    g.links.push_back(Link(6, 0, 7, 0));
    ::gui::NodeLink to_loss;
    to_loss.id = 900; to_loss.from_node = 7; to_loss.from_pin = 711; to_loss.to_node = 9; to_loss.to_pin = 901;
    ::gui::NodeLink labels;
    labels.id = 901; labels.from_node = 1; labels.from_pin = 112; labels.to_node = 9; labels.to_pin = 902;
    ::gui::NodeLink to_sgd;
    to_sgd.id = 902; to_sgd.from_node = 9; to_sgd.from_pin = 911; to_sgd.to_node = 10; to_sgd.to_pin = 1001;
    g.links.push_back(to_loss);
    g.links.push_back(labels);
    g.links.push_back(to_sgd);
    return g;
}

}  // namespace cyxwiz::test::cross_attention_graph
