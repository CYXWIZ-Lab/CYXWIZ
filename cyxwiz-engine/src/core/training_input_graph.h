#pragma once

// Graph walks shared by training_input_preparation.cpp and
// prepared_step_run.cpp (TOFIX178 S0-f2).

#include "graph_fingerprint.h"
#include "graph_topology_utils.h"
#include "loss_node_types.h"

#include <set>
#include <string>
#include <unordered_map>
#include <vector>

namespace cyxwiz::training_input {

inline const gui::MLNode* FindNode(const std::vector<gui::MLNode>& nodes, int id) {
    for (const auto& node : nodes)
        if (node.id == id) return &node;
    return nullptr;
}

inline int PinIndex(const std::vector<gui::NodePin>& pins, int pin_id) {
    for (size_t i = 0; i < pins.size(); ++i)
        if (pins[i].id == pin_id) return static_cast<int>(i);
    return -1;
}

// Borrow nodes for one synchronous pass. Both the editor and executor
// resolve stable pin IDs to positions using the same validation rules.
class NodeIndex {
public:
    explicit NodeIndex(const std::vector<gui::MLNode>& nodes) {
        nodes_.reserve(nodes.size());
        for (const auto& node : nodes) nodes_.emplace(node.id, &node);
    }

    const gui::MLNode* Find(int id) const {
        const auto it = nodes_.find(id);
        return it == nodes_.end() ? nullptr : it->second;
    }

    template <typename Visit>
    bool VisitLinks(const std::vector<gui::NodeLink>& links, Visit visit, std::string& error,
                    const std::set<int>* slice = nullptr) const {
        for (const auto& link : links) {
            if (slice && (!slice->count(link.from_node) || !slice->count(link.to_node))) continue;
            const auto* from = Find(link.from_node);
            const auto* to = Find(link.to_node);
            if (!from || !to) {
                error = "Pipeline link " + std::to_string(link.id) + " references a missing node";
                return false;
            }
            if (IsOutsideTheModel(from->type) || IsOutsideTheModel(to->type)) continue;
            const int output = PinIndex(from->outputs, link.from_pin);
            const int input = PinIndex(to->inputs, link.to_pin);
            if (output < 0 || input < 0) {
                error = "Pipeline link " + std::to_string(link.id) + " references a missing pin";
                return false;
            }
            visit(*from, *to, output, input);
        }
        return true;
    }

private:
    std::unordered_map<int, const gui::MLNode*> nodes_;
};

inline bool IsSource(const gui::MLNode& node) {
    return node.type == gui::NodeType::DataInput;
}

// Time series graphs choose their own partitions. Share the split and
// training-input selection between the executor and the Last run view.
inline const gui::MLNode* FindTrainingSplit(const std::vector<gui::MLNode>& nodes) {
    const gui::MLNode* split = nullptr;
    for (const auto& node : nodes) {
        if (node.type == gui::NodeType::TimeSeriesWindow || node.type == gui::NodeType::TimeSeriesSplit) return nullptr;
        if (node.type == gui::NodeType::DataSplit && !split) split = &node;
    }
    return split;
}

inline int FindTrainingFeeder(const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links) {
    const auto entry_of = [&](gui::NodeType type) -> int {
        for (const auto& node : nodes) {
            if (node.type != type) continue;
            for (const auto& link : links) {
                if (link.to_node != node.id || PinIndex(node.inputs, link.to_pin) != 0) continue;
                const gui::MLNode* source = FindNode(nodes, link.from_node);
                return source && PinIndex(source->outputs, link.from_pin) == 0 ? link.from_node : -1;
            }
        }
        return -1;
    };
    const int feeder = entry_of(gui::NodeType::DataSplit);
    return feeder >= 0 ? feeder : entry_of(gui::NodeType::DataLoader);
}

inline std::string DatasetName(const gui::MLNode& node) {
    const auto it = node.parameters.find("dataset_name");
    return it == node.parameters.end() ? std::string() : it->second;
}

// A time-to-event graph's event column (TOFIX269 269.1): the Data Split's
// Event column when it names one, else the Data Input's, spaces trimmed.
// The one rule for the compiler, the pipeline run's split policy and the
// views (TOFIX272).
inline std::string EventColumnOf(const gui::MLNode& data_input, const gui::MLNode* split) {
    const auto trimmed = [](const gui::MLNode& node) {
        const auto it = node.parameters.find("event_column");
        if (it == node.parameters.end()) return std::string();
        const std::string& value = it->second;
        const auto first = value.find_first_not_of(" \t\r\n");
        if (first == std::string::npos) return std::string();
        return value.substr(first, value.find_last_not_of(" \t\r\n") - first + 1);
    };
    if (split) {
        std::string event = trimmed(*split);
        if (!event.empty()) return event;
    }
    return trimmed(data_input);
}

// The Cox Models the Data Split's training rows come through in a graph
// that trains nothing (no built-in loss, no node with a Loss output): the
// data steps fit them, the split keeps their event's shares and the folds
// score their risk (TOFIX272 272.3). Empty for a graph that trains: its loss
// decides. In graph order.
inline std::vector<const gui::MLNode*> FittedCoxModels(const std::vector<gui::MLNode>& nodes,
                                                       const std::vector<gui::NodeLink>& links) {
    if (!FindTrainingSplit(nodes)) return {};
    for (const auto& node : nodes) {
        if (IsBuiltInLossNodeType(node.type)) return {};
        for (const auto& pin : node.outputs)
            if (pin.type == gui::PinType::Loss) return {};
    }
    const int feeder = TrainingInputFeeder(nodes, links);
    if (feeder < 0) return {};
    const auto before = CollectAncestorNodeIds(feeder, links);  // the feeder too
    std::vector<const gui::MLNode*> models;
    for (const auto& node : nodes)
        if (node.type == gui::NodeType::CoxModel && before.count(node.id)) models.push_back(&node);
    return models;
}

// `node` and every node before it.
inline std::set<int> Upstream(const std::vector<gui::NodeLink>& links, int node) {
    const auto ids = CollectAncestorNodeIds(node, links);
    return {ids.begin(), ids.end()};
}

}  // namespace cyxwiz::training_input
