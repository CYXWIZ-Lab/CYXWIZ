#pragma once

#include "graph_model.h"

#include <cyxwiz/tensor.h>

#include <map>
#include <optional>
#include <string>
#include <unordered_set>
#include <vector>

namespace cyxwiz {

/**
 * Pin-preserving node record for the selected training path.
 *
 * This is intentionally passive in the first graph-runtime slice: existing
 * training still consumes TrainingConfiguration::layers, while future
 * GraphExecutableModel work can consume this plan without re-walking GUI nodes
 * or guessing pin roles.
 */
struct CompiledGraphNode {
    gui::NodeType type;
    int node_id = -1;
    std::string name;
    std::map<std::string, std::string> parameters{};
    std::vector<int> input_pin_ids{};
    std::vector<int> output_pin_ids{};
    // The input pins the node's metadata marks not required (TOFIX251
    // 251.16: a Length Regulator's Predicted durations): a layer with several
    // inputs runs with an empty tensor there when nothing is wired.
    std::vector<int> optional_input_pin_ids{};
    // It runs on pictures, [H, W, C, N]: a layer over height and width, a layer
    // or a merge among them, the Flatten or global pool that makes rows of them
    // (MarkPictureNodes).
    bool on_pictures{};
};

struct CompiledGraphEdge {
    int from_node_id = -1;
    int from_pin_id = -1;
    int to_node_id = -1;
    int to_pin_id = -1;
    // Rows as steps (TOFIX251 251.20a): the edge gives its layer the data's
    // rows [N, C*L], channel after channel, as the steps [N, L, C] this [L, C]
    // names (torch's x.view(N, C, L).transpose(1, 2)). Compile sets it where a
    // layer that reads steps reads the data itself. Empty: the pin's tensor as
    // it is. One [L, C] for the whole plan.
    std::vector<size_t> rows_as_steps{};
    // Rows as pictures (TOFIX222): the edge gives its node the rows [N, H, W, C]
    // of a part of the batch as [H, W, C, N], this [H, W, C]. Set where a layer
    // over height and width reads that part, or a node beside one does
    // (MarkPictureNodes). Empty: the pin's tensor as it is.
    std::vector<size_t> rows_as_picture{};
    // The other way: a model that reads parts of the batch and ends on pictures
    // gives its loss the rows [N, H, W, C], as the batch holds the answer.
    bool picture_as_rows{};
};

// What Compile bound a part of the batch to (TOFIX251 251.13, TOFIX222): a Data
// Loader with a saved list gives each part on its own pin, and each pin feeds
// the model (Input), the loss's targets through data steps only (Target), or
// nothing that trains (Unwired).
enum class FieldRole { Unwired, Input, Target };

struct CompiledFieldPin {
    std::string name;  // the part's name, as Batch::fields names it
    int pin_id = -1;   // the output pin it leaves by; -1: the node has no such pin
    FieldRole role = FieldRole::Unwired;
    bool lengths_padded = false;  // rows padded at the end; the part carries each row's length
    DataType dtype = DataType::Float32;
    // The node with that pin; -1: the field node. A Pitch node's parts leave
    // by its own pins (TOFIX251 251.20b).
    int node_id = -1;
    // One row, when Compile knows it (the longest of padded rows); else empty.
    std::vector<size_t> sample_shape;
    // The id of its type of data (data_types.h); empty for a part no pin of a
    // Data Loader gives.
    std::string type{};
    // Rows of ids: the one that fills up a shorter row, so a row's own steps
    // can be counted from its ids.
    std::optional<int64_t> pad_id{};
    // Of a part no pin gives: the pin it is made of (PartReader::MakePart).
    std::string made_of{};

    bool operator==(const CompiledFieldPin&) const = default;
};

// One loss node of the plan and its pins (TOFIX251 251.15): the model gives
// a prediction on each head's Predictions pin, and its backward is seeded on
// every head at once.
struct CompiledLossHead {
    int loss_node_id = -1;
    int prediction_pin_id = -1;
    int label_target_pin_id = -1;
    int loss_output_pin_id = -1;

    bool operator==(const CompiledLossHead&) const = default;
};

struct CompiledGraphPlan {
    bool available = false;
    std::vector<CompiledGraphNode> nodes;
    std::vector<CompiledGraphEdge> edges;

    // A source with named parts: each part's pin and role, in pin order
    // (TrainingConfiguration::fields). Empty: the batch is one input.
    std::vector<CompiledFieldPin> field_pins;
    // The node whose output pins carry those parts (TrainingConfiguration::
    // field_node_id); -1 without parts. A part of another node names it
    // (CompiledFieldPin::node_id). A named forward gives each part on its pin,
    // and nothing runs at, or flows back through, a node that carries parts.
    int field_node_id = -1;

    int data_node_id = -1;
    // -1 for a dataset.v2 Data Input (its one output is Dataset; a paired
    // speech set's parts leave by its Data Loader, field_pins).
    int data_pin_id = -1;
    int label_pin_id = -1;
    // Every loss node, in the losses' order (TrainingConfiguration::losses):
    // one for a one-loss graph. The first is the one a single-head reader
    // (the code export, the prediction form check) takes.
    std::vector<CompiledLossHead> heads;
    int optimizer_node_id = -1;

    int NodeOf(const CompiledFieldPin& pin) const { return pin.node_id >= 0 ? pin.node_id : field_node_id; }
    bool CarriesFields(int node_id) const {
        if (field_node_id >= 0 && node_id == field_node_id) return true;
        for (const auto& pin : field_pins)
            if (pin.node_id >= 0 && pin.node_id == node_id) return true;
        return false;
    }

    bool IsLossNode(int node_id) const {
        for (const auto& head : heads)
            if (head.loss_node_id == node_id) return true;
        return false;
    }
};

// Add, Multiply and Average broadcast as PyTorch does, on inputs of one rank:
// where two shapes differ, one of them is 1 there (a speaker's [1, D] added to
// every token of a [T, D] text). Any other pair is refused, naming both shapes.
inline bool IsBroadcastingMerge(gui::NodeType type) {
    return type == gui::NodeType::Add || type == gui::NodeType::Multiply || type == gui::NodeType::Average;
}

// The shape two merged inputs give: equal shapes give themselves; empty when
// they do not meet (another rank, or two sizes other than 1 on an axis).
inline std::optional<std::vector<size_t>> MergeBroadcastShape(const std::vector<size_t>& a,
                                                              const std::vector<size_t>& b) {
    if (a.size() != b.size()) return std::nullopt;
    std::vector<size_t> merged = a;
    for (size_t axis = 0; axis < a.size(); ++axis) {
        if (a[axis] == b[axis]) continue;
        if (a[axis] != 1 && b[axis] != 1) return std::nullopt;
        merged[axis] = a[axis] == 1 ? b[axis] : a[axis];
    }
    return merged;
}

CompiledGraphPlan BuildCompiledGraphPlan(
    const std::vector<gui::MLNode>& nodes,
    const std::vector<gui::NodeLink>& links,
    const std::vector<int>& sorted_node_ids,
    const std::unordered_set<int>& training_path_ids,
    int data_node_id,
    const std::vector<int>& loss_node_ids,
    int optimizer_node_id);

} // namespace cyxwiz
