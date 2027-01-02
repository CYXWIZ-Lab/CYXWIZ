#pragma once

// Graph walks shared by training_input_preparation.cpp and
// prepared_step_run.cpp (TOFIX178 S0-f2).

#include "column_role_exclusions.h"
#include "graph_fingerprint.h"
#include "graph_label_column.h"
#include "graph_topology_utils.h"
#include "loss_node_types.h"
#include "speaker_layers.h"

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

// Prefer the path reaching a loss, then a loader in a partially built
// graph. An unfinished, unrelated split must not change a training run.
inline const gui::MLNode* FindTrainingSplit(const std::vector<gui::MLNode>& nodes,
                                            const std::vector<gui::NodeLink>& links) {
    std::vector<int> losses, loaders;
    for (const auto& node : nodes) {
        if (IsBuiltInLossNodeType(node.type)) losses.push_back(node.id);
        if (node.type == gui::NodeType::DataLoader) loaders.push_back(node.id);
    }
    const auto incoming = BuildIncomingNodeMap(links);
    const auto to_loss = CollectAncestorsOf(losses, incoming);
    const auto to_loader = CollectAncestorsOf(loaders, incoming);
    const gui::MLNode* split = nullptr;
    int best = -1;
    for (const auto& node : nodes) {
        if (node.type != gui::NodeType::DataSplit) continue;
        const int rank = to_loss.count(node.id) ? 2 : to_loader.count(node.id) ? 1 : 0;
        if (rank > best) {
            split = &node;
            best = rank;
        }
    }
    if (!split || (!loaders.empty() && best == 0)) return nullptr;
    for (const auto& node : nodes) {
        if (node.type != gui::NodeType::TimeSeriesWindow && node.type != gui::NodeType::TimeSeriesSplit) continue;
        if (CollectAncestorNodeIds(split->id, incoming).count(node.id) ||
            CollectReachableNodeIds(split->id, links).count(node.id)) return nullptr;
    }
    return split;
}

inline int FindTrainingFeeder(const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links) {
    const auto* split = FindTrainingSplit(nodes, links);
    for (const auto& node : nodes) {
        if (split ? &node != split : node.type != gui::NodeType::DataLoader) continue;
        for (const auto& link : links) {
            if (link.to_node != node.id || PinIndex(node.inputs, link.to_pin) != 0) continue;
            const auto* source = FindNode(nodes, link.from_node);
            return source && PinIndex(source->outputs, link.from_pin) == 0 ? link.from_node : -1;
        }
    }
    return -1;
}

inline std::string DatasetName(const gui::MLNode& node) {
    const auto it = node.parameters.find("dataset_name");
    return it == node.parameters.end() ? std::string() : it->second;
}

// A time-to-event graph's event column (TOFIX269 269.1): the Data Split's
// Event column when it names one, else the Data Input's.
// The one rule for the compiler, the pipeline run's split policy and the
// views (TOFIX272).
inline std::string EventColumnOf(const gui::MLNode& data_input, const gui::MLNode* split) {
    if (split) {
        std::string event = DeclaredColumn(*split, "event_column");
        if (!event.empty()) return event;
    }
    return ChosenColumn(data_input, "event_column");
}

// The column whose rows stay in one part of the split: the Data Split's Keep
// together when it names one, else the Data Input's column with the use Group.
// One rule for the compiler and the pipeline run's split policy.
inline std::string GroupColumnOf(const gui::MLNode& data_input, const gui::MLNode* split) {
    if (split) {
        std::string group = DeclaredColumn(*split, kSplitGroupColumnParameter);
        if (!group.empty()) return group;
    }
    for (auto& [column, role] : RoleKeptOutColumns(data_input, DataInputLabelColumn(data_input), nullptr))
        if (role == "group") return column;
    return {};
}

// `node` and every node before it.
inline std::set<int> Upstream(const std::vector<gui::NodeLink>& links, int node) {
    const auto ids = CollectAncestorNodeIds(node, links);
    return {ids.begin(), ids.end()};
}

}  // namespace cyxwiz::training_input
