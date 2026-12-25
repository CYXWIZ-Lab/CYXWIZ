#pragma once

#include "node_editor.h"

#include <imnodes.h>
#include <algorithm>
#include <cmath>
#include <unordered_map>
#include <utility>

namespace gui::detail {

// ImNodes already owns the ordered selection. Reuse the editor's storage
// instead of comparing every ID against the previous selection every frame.
inline void ReadCanvasSelection(std::vector<int>& ids) {
    ids.resize(ImNodes::NumSelectedNodes());
    if (!ids.empty()) ImNodes::GetSelectedNodes(ids.data());
}

inline std::vector<int> NodesInFrame(const CanvasFrame& frame, const std::vector<MLNode>& nodes,
                                     const std::map<int, ImVec2>& cached, const std::map<int, ImVec2>& pending) {
    std::vector<int> inside;
    for (const auto& node : nodes) {
        const auto waiting = pending.find(node.id);
        const auto placed = cached.find(node.id);
        if (waiting == pending.end() && placed == cached.end()) continue;
        const ImVec2 pos = waiting != pending.end() ? waiting->second : placed->second;
        if (pos.x >= frame.position.x && pos.x <= frame.position.x + frame.size.x &&
            pos.y >= frame.position.y && pos.y <= frame.position.y + frame.size.y)
            inside.push_back(node.id);
    }
    return inside;
}

struct GraphRemoval {
    std::set<int> ids;
    std::set<std::string> datasets;
    bool skipped_members = false;
};

inline GraphRemoval PlanGraphRemoval(const std::set<int>& selected, const std::vector<MLNode>& nodes,
                                     const std::vector<SubgraphData>& subgraphs) {
    GraphRemoval plan;
    for (const auto& node : nodes)
        if (selected.contains(node.id)) plan.ids.insert(node.id);
    // A member is removable only through its wrapper. Expanded members have
    // live canvas copies. Collapsed members still own datasets and run data.
    for (const auto& graph : subgraphs) {
        const bool remove = plan.ids.contains(graph.subgraph_node_id);
        for (const auto& member : graph.internal_nodes) {
            if (remove) plan.ids.insert(member.id);
            else if (plan.ids.erase(member.id)) plan.skipped_members = true;
        }
    }
    if (plan.ids.empty()) return plan;

    // Pasting a Data Input can give two nodes the same registered dataset.
    // Only collect names leaving this graph with their last reference.
    const auto visit_inputs = [&](auto visit) {
        const auto inspect = [&](const MLNode& node) {
            if (node.type != NodeType::DataInput) return;
            const auto it = node.parameters.find("dataset_name");
            if (it != node.parameters.end() && !it->second.empty()) visit(node.id, it->second);
        };
        for (const auto& node : nodes) inspect(node);
        for (const auto& graph : subgraphs)
            if (!graph.expanded) for (const auto& node : graph.internal_nodes) inspect(node);
    };
    visit_inputs([&](int id, const std::string& name) {
        if (plan.ids.contains(id)) plan.datasets.insert(name);
    });
    if (!plan.datasets.empty()) visit_inputs([&](int id, const std::string& name) {
        if (!plan.ids.contains(id)) plan.datasets.erase(name);
    });
    return plan;
}

inline void EraseGraphNodes(const std::set<int>& ids, std::vector<MLNode>& nodes,
                            std::vector<NodeLink>& links, std::vector<SubgraphData>& subgraphs,
                            std::vector<NodeGroup>& groups, std::map<int, ImVec2>& cached,
                            std::map<int, ImVec2>& pending) {
    std::erase_if(links, [&](const auto& link) { return ids.contains(link.from_node) || ids.contains(link.to_node); });
    std::erase_if(subgraphs, [&](const auto& graph) { return ids.contains(graph.subgraph_node_id); });
    std::erase_if(nodes, [&](const auto& node) { return ids.contains(node.id); });
    for (auto& group : groups) std::erase_if(group.node_ids, [&](int id) { return ids.contains(id); });
    for (int id : ids) {
        cached.erase(id);
        pending.erase(id);
    }
}

// Resize from the size at mouse-down. The pointer may start anywhere
// inside the corner handle, several pixels short of the frame's edge.
inline ImVec2 ResizedFrame(ImVec2 initial, ImVec2 drag, float zoom) {
    return {std::max(100.0f, initial.x + drag.x / zoom), std::max(80.0f, initial.y + drag.y / zoom)};
}

inline bool CanvasHasKeyboard() {
    return ImGui::IsWindowFocused(ImGuiFocusedFlags_RootAndChildWindows) && !ImGui::GetIO().WantTextInput;
}

inline bool CanvasDeletePressed() {
    return CanvasHasKeyboard() && ImGui::IsKeyPressed(ImGuiKey_Delete, false);
}

// Preserve selection order for fresh ID assignment. Scan the graph once,
// including collapsed members, before copying any node payloads.
inline bool CopyGraphSelection(ClipboardData& output, const std::vector<int>& ids,
                               const std::vector<MLNode>& nodes, const std::vector<NodeLink>& links,
                               const std::vector<SubgraphData>& subgraphs,
                               const std::map<int, ImVec2>& cached, const std::map<int, ImVec2>& pending) {
    output.valid = false;
    std::unordered_map<int, const MLNode*> selected;
    selected.reserve(ids.size());
    for (int id : ids) selected.emplace(id, nullptr);
    for (const auto& graph : subgraphs)
        for (const auto& member : graph.internal_nodes)
            if (selected.count(member.id)) return false;
    for (const auto& node : nodes) {
        auto it = selected.find(node.id);
        if (it == selected.end()) continue;
        if (node.type == NodeType::Subgraph) return false;
        it->second = &node;
    }
    if (selected.size() != ids.size()) return false;
    for (const auto& [id, node] : selected)
        if (!node) return false;

    output.nodes.clear();
    output.nodes.reserve(ids.size());
    output.links.clear();
    output.positions.clear();
    output.frame.reset();
    for (int id : ids) {
        output.nodes.push_back(*selected.at(id));
        if (auto p = pending.find(id); p != pending.end()) output.positions.emplace(id, p->second);
        else if (auto c = cached.find(id); c != cached.end()) output.positions.emplace(id, c->second);
    }
    for (const auto& link : links)
        if (selected.count(link.from_node) && selected.count(link.to_node)) output.links.push_back(link);
    output.valid = true;
    return true;
}

inline bool CanvasLayoutMoved(const GraphSnapshot& press, const std::map<int, ImVec2>& positions,
                              const std::vector<CanvasFrame>& frames) {
    const auto moved = [](ImVec2 a, ImVec2 b) {
        return std::abs(a.x - b.x) > 0.5f || std::abs(a.y - b.y) > 0.5f;
    };
    if (press.frames.size() != frames.size()) return false;
    for (size_t i = 0; i < frames.size(); ++i) {
        if (press.frames[i].id != frames[i].id) return false;
        if (moved(press.frames[i].position, frames[i].position) ||
            moved(press.frames[i].size, frames[i].size)) return true;
    }
    auto before = press.positions.begin();
    for (const auto& [id, pos] : positions) {
        while (before != press.positions.end() && before->first < id) ++before;
        if (before == press.positions.end()) break;
        if (before->first == id && moved(before->second, pos)) return true;
    }
    return false;
}

}  // namespace gui::detail
