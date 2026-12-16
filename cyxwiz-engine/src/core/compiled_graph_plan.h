#pragma once

#include "graph_model.h"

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
};

struct CompiledGraphEdge {
    int from_node_id = -1;
    int from_pin_id = -1;
    int to_node_id = -1;
    int to_pin_id = -1;
};

struct CompiledGraphPlan {
    bool available = false;
    std::vector<CompiledGraphNode> nodes;
    std::vector<CompiledGraphEdge> edges;

    int data_node_id = -1;
    int data_pin_id = -1;
    int label_pin_id = -1;
    int prediction_pin_id = -1;
    int label_target_pin_id = -1;
    int loss_node_id = -1;
    int loss_output_pin_id = -1;
    int optimizer_node_id = -1;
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
    int loss_node_id,
    int optimizer_node_id);

} // namespace cyxwiz
