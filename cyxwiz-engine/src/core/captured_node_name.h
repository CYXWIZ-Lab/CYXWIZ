#pragma once

#include "model_builder.h"

namespace cyxwiz {
// Shipped patterns can leave a symbolic width in their display name. Resolve
// only those labels from the compiled layer, preserving custom names and IDs.
inline std::string CapturedNodeName(const BuiltModuleProvenance& layer) {
    auto dimension = [&](const char* key) -> std::string {
        const auto it = layer.configured_parameters.find(key);
        if (it == layer.configured_parameters.end() ||
            it->second.find_first_not_of("0123456789") != std::string::npos) return {};
        return it->second;
    };
    if (layer.node_type == gui::NodeType::Embedding && layer.node_name == "Embedding 10k x N") {
        const auto rows = dimension("num_embeddings"), width = dimension("embedding_dim");
        if (!rows.empty() && !width.empty()) return "Embedding " + rows + " x " + width;
        return "Embedding";
    }
    if (layer.node_type == gui::NodeType::Dense && layer.node_name == "Dense N") {
        if (auto units = dimension("units"); !units.empty()) return "Dense " + units;
    }
    return layer.node_name.empty() ? layer.module_name : layer.node_name;
}
}  // namespace cyxwiz
