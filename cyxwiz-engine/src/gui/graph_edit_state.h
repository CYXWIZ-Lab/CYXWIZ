#pragma once

#include "node_editor.h"

#include <cmath>
#include <unordered_map>
#include <utility>

namespace gui::detail {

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
