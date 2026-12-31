#pragma once

#include "media_row_filter.h"
#include "pipeline_runtime_capabilities.h"
#include "training_input_graph.h"

#include <nlohmann/json.hpp>

#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace cyxwiz {

// Project a full run or a Run Step slice after recipe expansion. Keep the
// split policy on the document even though training owns the Split node.
inline std::unordered_set<int> LeaveTrainingNodesOut(const std::vector<gui::MLNode>& nodes,
                                                    nlohmann::json& pipeline) {
    using Json = nlohmann::json;
    auto& steps = pipeline.at("nodes").get_ref<Json::array_t&>();
    auto& links = pipeline.at("links").get_ref<Json::array_t&>();
    const training_input::NodeIndex index(nodes);
    // A step that leaves recordings or pictures out is training's too: a set of
    // files is no table. Its first pin tells.
    std::vector<gui::NodeLink> first_pins;
    first_pins.reserve(links.size());
    for (const auto& link : links) {
        const auto* to = index.Find(link.at("end_node").get<int>());
        if (!to || to->inputs.empty() || link.value("end_pin_index", 0) != 0) continue;
        gui::NodeLink into{};
        into.from_node = link.at("start_node").get<int>();
        into.to_node = to->id;
        into.to_pin = to->inputs.front().id;
        first_pins.push_back(into);
    }
    std::unordered_set<int> omitted;
    std::vector<int> pending;
    for (const auto& step : steps) {
        const auto* node = index.Find(step.at("id").get<int>());
        if (!node || !(IsTrainingOnlyNode(node->type) || ReadsMediaFiles(*node, nodes, first_pins))) continue;
        omitted.insert(node->id);
        if (node->type == gui::NodeType::DataLoader) pending.push_back(node->id);
    }
    if (omitted.empty()) return omitted;

    // A Normalize fed by a loader runs on its batches. Follow chains of
    // training transforms through their primary input only. A disconnected
    // transform or a table step on another branch still needs validation.
    if (!pending.empty()) {
        std::unordered_set<gui::NodeType> transforms;
        for (const auto& capability : GetPipelineSupportedTrainingRoleCapabilities())
            if (capability.role == PipelineTrainingSupportRole::Preprocessing)
                transforms.insert(capability.node_type);
        std::unordered_map<int, std::vector<int>> downstream;
        for (const auto& link : links) {
            if (link.value("end_pin_index", 0) != 0) continue;
            const auto* to = index.Find(link.at("end_node").get<int>());
            if (to && transforms.contains(to->type))
                downstream[link.at("start_node").get<int>()].push_back(to->id);
        }
        while (!pending.empty()) {
            const auto next = downstream.find(pending.back());
            pending.pop_back();
            if (next == downstream.end()) continue;
            for (int id : next->second)
                if (omitted.insert(id).second) pending.push_back(id);
        }
    }
    std::erase_if(steps, [&](const Json& step) { return omitted.contains(step.at("id").get<int>()); });
    std::erase_if(links, [&](const Json& link) {
        return omitted.contains(link.at("start_node").get<int>()) ||
               omitted.contains(link.at("end_node").get<int>());
    });
    return omitted;
}

}  // namespace cyxwiz
