#pragma once

#include "graph_document.h"
#include <nlohmann/json.hpp>
#include <algorithm>
#include <limits>
#include <map>
#include <set>

namespace cyxwiz::graph_pins {

// Persist every slot, including unconnected and optional inputs. The node
// factory still defines the contract and link indexes still define routing.
inline constexpr char kKey[] = "pin_identity_v1";

inline nlohmann::json Save(const gui::MLNode& node) {
    auto slots = nlohmann::json::array();
    for (const auto& pin : node.inputs) slots.push_back({0, pin.id, int(pin.type), pin.name});
    for (const auto& pin : node.outputs) slots.push_back({1, pin.id, int(pin.type), pin.name});
    return slots;
}

// Called after dynamic pins, subgraph wrappers and legacy link migrations.
// Either the entire identity map agrees with the rebuilt contract or we
// retain the factory IDs. Never route a wire by an ID from the file.
inline bool Restore(const nlohmann::json& content, GraphDocument& graph) {
    const auto& nodes = content.at("nodes");
    if (nodes.empty() || nodes.size() != graph.nodes.size()) return false;
    const bool explicit_ids = nodes.front().contains(kKey);
    std::map<int, int> ids;
    std::set<int> used;
    for (size_t i = 0; i < graph.nodes.size(); ++i) {
        const auto& node = graph.nodes[i];
        const auto slots = nodes[i].find(kKey);
        if ((slots != nodes[i].end()) != explicit_ids) return false;
        if (explicit_ids && (!slots->is_array() || slots->size() != node.inputs.size() + node.outputs.size()))
            return false;
        size_t index = 0;
        const auto add = [&](const gui::NodePin& pin, int direction) {
            int id = 0;
            if (explicit_ids) {
                const auto& slot = (*slots)[index++];
                if (!slot.is_array() || slot.size() != 4 || slot[0] != direction ||
                    !slot[1].is_number_integer() || slot[2] != int(pin.type) || slot[3] != pin.name)
                    return false;
                // Keep headroom for future editing, including duplicating the graph.
                const auto value = slot[1].get<std::uint64_t>();
                if (!value || value > (std::numeric_limits<int>::max)() / 2) return false;
                id = static_cast<int>(value);
                if (!used.insert(id).second) return false;
            }
            return ids.emplace(pin.id, id).second;
        };
        for (const auto& pin : node.inputs) if (!add(pin, 0)) return false;
        for (const auto& pin : node.outputs) if (!add(pin, 1)) return false;
    }
    if (!explicit_ids) {
        // Older files only stored IDs on links. A freshly authored graph
        // assigned pins consecutively, but replacing factory pins on load
        // left gaps. Use that allocation only when every saved end agrees.
        const auto& links = content.at("links");
        if (links.empty() || links.size() != graph.links.size()) return false;
        int next = 1;
        for (auto& entry : ids) entry.second = next++;
        for (size_t i = 0; i < graph.links.size(); ++i) {
            const auto& edge = graph.links[i];
            const auto& saved = links[i];
            if (!saved.contains("from_pin") || !saved.contains("to_pin") ||
                saved.at("from_pin") != ids.at(edge.from_pin) ||
                saved.at("to_pin") != ids.at(edge.to_pin)) return false;
        }
    }
    for (auto& node : graph.nodes) {
        for (auto& pin : node.inputs) pin.id = ids.at(pin.id);
        for (auto& pin : node.outputs) pin.id = ids.at(pin.id);
    }
    for (auto& edge : graph.links) {
        edge.from_pin = ids.at(edge.from_pin);
        edge.to_pin = ids.at(edge.to_pin);
    }
    if (!used.empty()) graph.next_pin_id = std::max(graph.next_pin_id, *used.rbegin() + 1);
    return true;
}

} // namespace cyxwiz::graph_pins
