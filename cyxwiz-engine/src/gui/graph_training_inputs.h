#pragma once

#include "../core/graph_compiler.h"

#include <algorithm>
#include <string>
#include <vector>

namespace gui::detail {

// The report looks up names by the same source IDs that FindMissingTrainingValues
// places in its blocks. Keep the original names even if the canvas changes.
inline std::vector<MLNode> MissingValueSources(const std::vector<MLNode>& nodes,
                                               const cyxwiz::TrainingConfiguration& config) {
    std::vector<MLNode> sources;
    sources.reserve(3);
    for (const int id : {config.data_source_node_id, config.dataset_roles.dev.source_node_id,
                         config.dataset_roles.test.source_node_id}) {
        if (id < 0 || std::any_of(sources.begin(), sources.end(), [id](const MLNode& n) { return n.id == id; }))
            continue;
        const auto it = std::find_if(nodes.begin(), nodes.end(), [id](const MLNode& n) { return n.id == id; });
        if (it != nodes.end()) sources.push_back(*it);
    }
    return sources;
}

struct TrainingStepInputs {
    std::vector<NodeType> types;
    std::vector<MLNode> label_steps;
};

// ResolveRuntimeLabelColumn only asks whether a step takes the requested
// label. The missing-value check can request the primary target instead.
// Keep one witness for each column and leave capability lookup on the worker.
inline TrainingStepInputs CaptureTrainingSteps(const std::vector<MLNode>& nodes,
                                               const std::string& label, const std::string& primary) {
    TrainingStepInputs inputs;
    inputs.types.reserve(nodes.size());
    bool need_label = !label.empty();
    bool need_primary = !primary.empty() && primary != label;
    for (const auto& node : nodes) {
        inputs.types.push_back(node.type);
        if (!need_label && !need_primary) continue;
        const auto it = node.parameters.find("label_col");
        if (it == node.parameters.end()) continue;
        if (need_label && it->second == label)
            need_label = false;
        else if (need_primary && it->second == primary)
            need_primary = false;
        else
            continue;
        inputs.label_steps.push_back(node);
    }
    return inputs;
}

}  // namespace gui::detail
