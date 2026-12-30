#pragma once
#include "studio_live_debug.h"
#include "studio_pin_binding.h"
#include "graph_compiler.h"
#include "graph_executable_model.h"
#include <algorithm>

namespace cyxwiz::studio_pins {
inline const char* Kind(bool backward, bool returning) {
    return returning ? "Backward return" : backward ? "Backward arrival" : "Forward output";
}
inline const char* Status(PinStatus status) {
    switch (status) {
        case PinStatus::Muted: return "Muted";
        case PinStatus::Waiting: return "Waiting";
        case PinStatus::Unbound: return "No binding";
        case PinStatus::Unobserved: return "No observation";
        case PinStatus::Unsupported: return "Unsupported";
        case PinStatus::Skipped: return "Skipped";
        case PinStatus::Unwired: return "Unwired";
        case PinStatus::NoDerivative: return "No derivative";
        case PinStatus::ZeroFill: return "Zero fill";
        case PinStatus::Unavailable: return "Payload unavailable";
        case PinStatus::NoMatch: return "No match";
        case PinStatus::Matched: return "First hit";
        case PinStatus::Stepped: return "Stepped";
    }
    return "Unknown";
}

inline std::string Label(const StudioRecording& graph, int id, int pin, bool input) {
    const auto* node = graph.Find(id);
    std::string name = node ? node->name : "Node";
    if (name == "Dense N") name = "Dense";
    name += " #" + std::to_string(id);
    if (pin < 0) return name + "   Module only";
    if (node) {
        auto it = node->pin_names.find(pin);
        if (it != node->pin_names.end() && !it->second.empty()) name += "   " + it->second;
    }
    return name + (input ? "   IN " : "   OUT ") + std::to_string(pin);
}
inline std::string Title(const StudioRecording& graph, const LiveWatch& w) {
    return Label(graph, w.node, w.pin, w.returning) + "   " + Kind(w.backward, w.returning);
}
inline bool SameTarget(const LiveWatch& a, const LiveWatch& b) {
    return a.node == b.node && a.pin == b.pin && a.backward == b.backward && a.returning == b.returning;
}

// Use executor routing, including ordered Split outputs and unwired optional
// slots. Sequential adapters only expose unambiguous outer boundaries.
inline std::vector<LiveWatch> Targets(const TrainingConfiguration& config, const StudioRecording& graph) {
    std::vector<LiveWatch> targets;
    auto add = [&](int id, size_t layer, int pin, bool input) {
        if (pin < 0) return;
        const auto* node = graph.Find(id);
        if (!node || std::none_of(node->pins.begin(), node->pins.end(),
            [&](auto port) { return port[0] == !input && port[1] == pin; })) return;
        if (!input) targets.push_back({id, layer, false, {}, pin});
        targets.push_back({id, layer, true, {}, pin, input});
    };
    if (!config.RunsOnGraphRuntime()) {
        for (size_t i = 0; i < config.layers.size(); ++i) {
            const int id = config.layers[i].node_id;
            const auto* node = graph.Find(id);
            if (!node) continue;
            const int out = StudioBoundaryPin(graph, *node, false);
            if (out >= 0) add(id, i, out, false);
            else {
                targets.push_back({id, i, false, {}});
                targets.push_back({id, i, true, {}});
            }
            add(id, i, StudioBoundaryPin(graph, *node, true), true);
        }
        return targets;
    }
    const auto& plan = config.graph_plan;
    const auto routes = GraphExecutableModel::BuildNodeEdges(plan);
    for (size_t i = 0; i < plan.nodes.size(); ++i) {
        const auto& node = plan.nodes[i];
        const int id = node.node_id;
        size_t layer = kGraphWatch;
        for (size_t j = 0; j < config.layers.size(); ++j)
            if (config.layers[j].node_id == id) { layer = j; break; }
        const auto& ops = config.graph_op_node_ids;
        if (layer == kGraphWatch && std::find(ops.begin(), ops.end(), id) == ops.end()) continue;
        if (node.type == gui::NodeType::Split) {
            for (int pin : node.output_pin_ids) add(id, layer, pin, false);
        } else add(id, layer, routes[i].output_pin, false);
        const auto& multi = config.multi_input_layer_node_ids;
        if (std::find(multi.begin(), multi.end(), id) != multi.end()) {
            // The executor inserts empty slots for declared optional inputs.
            for (int pin : node.input_pin_ids) add(id, layer, pin, true);
        } else {
            for (const auto& edge : routes[i].incoming) add(id, layer, edge.to_pin_id, true);
        }
    }
    return targets;
}

inline std::optional<LiveMarker> Rebound(const LiveMarker& old, const StudioRecording& graph,
                                         const std::vector<LiveWatch>& targets) {
    if (old.graph.project.empty() || old.graph.project != graph.project || !graph.revision) return {};
    LiveMarker next{graph, old.watches};
    for (auto& w : next.watches) {
        const auto* a = old.graph.Find(w.node);
        const auto* b = graph.Find(w.node);
        if (!a || !b || a->type != b->type || a->pins != b->pins) return {};
        auto found = std::find_if(targets.begin(), targets.end(), [&](const auto& t) { return SameTarget(t, w); });
        if (found == targets.end()) return {};
        w.layer = found->layer;
    }
    return next;
}
} // namespace cyxwiz::studio_pins
