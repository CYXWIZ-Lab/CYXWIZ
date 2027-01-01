#pragma once

#include "graph_compiler.h"

namespace cyxwiz {

// Resolve by input pin, not edge order or source node. Key and Value may
// share a source or use different outputs of one Split. Zero means that
// the compiler did not establish a consistent pair of [steps, width] shapes.
inline size_t CrossAttentionKeyLength(const TrainingConfiguration& config, const CompiledLayer& layer) {
    if (layer.input_shape.size() != 2 || !layer.input_shape[0] || !layer.input_shape[1]) return 0;
    for (const auto& node : config.graph_plan.nodes) {
        if (node.node_id != layer.node_id || node.input_pin_ids.size() < 3) continue;
        size_t keys = 0, values = 0;
        for (const auto& edge : config.graph_plan.edges) {
            if (edge.to_node_id != node.node_id) continue;
            const bool key = edge.to_pin_id == node.input_pin_ids[1];
            if (!key && edge.to_pin_id != node.input_pin_ids[2]) continue;
            const auto it = config.output_pin_shapes.find(edge.from_pin_id);
            if (it == config.output_pin_shapes.end() || it->second.size() != 2 ||
                it->second[1] != layer.input_shape[1] || !it->second[0]) return 0;
            auto& steps = key ? keys : values;
            if (steps) return 0;
            steps = it->second[0];
        }
        return keys == values ? keys : 0;
    }
    return 0;
}

}  // namespace cyxwiz
