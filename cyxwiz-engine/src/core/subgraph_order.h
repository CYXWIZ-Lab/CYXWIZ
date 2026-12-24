#pragma once

#include "graph_model.h"

#include <algorithm>
#include <functional>
#include <queue>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace cyxwiz {

// Borrowed only while the editor graph is unchanged. A broken graph still
// gets a display order, but never a training result inferred from that order.
struct SubgraphOrder {
    std::vector<const gui::MLNode*> steps;
    int primary_sink = -1;
};

// Share the live canvas lookup across expanded groups in one refresh.
// Collapsed groups need neither a canvas scan nor a copy of their steps.
class SubgraphIndex {
public:
    SubgraphIndex(const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links)
        : nodes_(nodes), links_(links) {}

    SubgraphOrder Order(const gui::SubgraphData& data) {
        if (data.expanded && !indexed_) {
            live_.reserve(nodes_.size());
            for (const auto& node : nodes_) live_.emplace(node.id, &node);
            for (const auto& link : links_) outgoing_[link.from_node].push_back(&link);
            indexed_ = true;
        }

        std::vector<const gui::MLNode*> members;
        std::unordered_map<int, size_t> slot;
        members.reserve(data.internal_nodes.size());
        slot.reserve(data.internal_nodes.size());
        for (const auto& stored : data.internal_nodes) {
            const auto* node = &stored;
            if (data.expanded) {
                const auto it = live_.find(stored.id);
                if (it == live_.end()) continue;
                node = it->second;
            }
            if (slot.emplace(node->id, members.size()).second) members.push_back(node);
        }

        const size_t count = members.size();
        bool valid = count == data.internal_nodes.size();
        // Boundary mappings contain internal pin IDs. Consume each input
        // exactly once, either at the boundary or via an internal edge.
        std::unordered_set<int> inputs;
        for (const auto* member : members)
            for (const auto& pin : member->inputs)
                if (!inputs.insert(pin.id).second) valid = false;
        for (int pin : data.input_pin_mappings)
            if (!inputs.erase(pin)) valid = false;
        std::vector<size_t> indegree(count);
        std::vector<std::vector<size_t>> next(count);
        const auto edge = [&](const gui::NodeLink& link) {
            const auto from = slot.find(link.from_node), to = slot.find(link.to_node);
            if (from == slot.end() || to == slot.end() || from == to) {
                valid = false;
                return;
            }
            const auto owns = [](const auto& pins, int id) {
                return std::any_of(pins.begin(), pins.end(), [id](const auto& pin) { return pin.id == id; });
            };
            if (!owns(members[from->second]->outputs, link.from_pin) ||
                !owns(members[to->second]->inputs, link.to_pin) || !inputs.erase(link.to_pin)) valid = false;
            next[from->second].push_back(to->second);
            ++indegree[to->second];
        };
        if (data.expanded) {
            for (const auto* member : members) {
                const auto it = outgoing_.find(member->id);
                if (it != outgoing_.end())
                    for (const auto* link : it->second) edge(*link);
            }
        } else {
            for (const auto& link : data.internal_links) edge(link);
        }

        // Always take the earliest stored step that is ready, even when a
        // later step just unlocked it. A FIFO queue changes this tie break.
        std::priority_queue<size_t, std::vector<size_t>, std::greater<size_t>> ready;
        size_t sink = count;
        for (size_t i = 0; i < count; ++i) {
            if (!indegree[i]) ready.push(i);
            if (next[i].empty()) {
                if (sink != count) valid = false;
                sink = i;
            }
        }
        SubgraphOrder result;
        result.steps.reserve(count);
        std::vector<bool> placed(count);
        size_t first = 0;
        while (result.steps.size() < count) {
            if (ready.empty()) {
                // As in the editor, break a cycle at the first unplaced step.
                valid = false;
                while (placed[first]) ++first;
                ready.push(first);
            }
            const size_t pick = ready.top();
            ready.pop();
            placed[pick] = true;
            result.steps.push_back(members[pick]);
            for (const auto to : next[pick])
                if (!placed[to] && --indegree[to] == 0) ready.push(to);
        }
        if (valid && inputs.empty() && sink != count && data.output_pin_mappings.size() == 1) {
            const auto& outputs = members[sink]->outputs;
            if (!outputs.empty() && outputs.front().id == data.output_pin_mappings.front())
                result.primary_sink = members[sink]->id;
        }
        return result;
    }

private:
    const std::vector<gui::MLNode>& nodes_;
    const std::vector<gui::NodeLink>& links_;
    bool indexed_ = false;
    std::unordered_map<int, const gui::MLNode*> live_;
    std::unordered_map<int, std::vector<const gui::NodeLink*>> outgoing_;
};

}  // namespace cyxwiz
