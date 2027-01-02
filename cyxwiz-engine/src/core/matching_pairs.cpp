#include "matching_pairs.h"

#include "node_value_reader.h"

#include <cyxwiz/layers/paired_embeddings.h>

#include <algorithm>
#include <unordered_set>

namespace cyxwiz {

std::string ReadPairedEmbeddings(const std::map<std::string, std::string>& parameters,
                                 PairedEmbeddingsSettings& settings) {
    NodeValueReader read{parameters};
    read.Choice(kPairFormParameter, kPairFormWords, settings.form);
    read.Real(kPairStartScaleParameter, settings.start_scale);
    if (settings.start_scale <= 0.0f || settings.start_scale > PairedEmbeddings::kMostScale)
        read.Refuse(kPairStartScaleParameter, read.Text(kPairStartScaleParameter),
                    "above 0 and at most " + std::to_string(static_cast<int>(PairedEmbeddings::kMostScale)));
    if (settings.form == MatchingPairsForm::Sigmoid) read.Real(kPairStartBiasParameter, settings.start_bias);
    return read.error;
}

std::array<std::vector<std::string>, 2> PairSideParts(const CompiledGraphPlan& plan, int paired_embeddings_id) {
    std::array<std::vector<std::string>, 2> sides;
    const auto node = std::find_if(plan.nodes.begin(), plan.nodes.end(), [paired_embeddings_id](const auto& n) {
        return n.node_id == paired_embeddings_id;
    });
    if (node == plan.nodes.end() || plan.field_node_id < 0) return sides;
    for (size_t side = 0; side < sides.size() && side < node->input_pin_ids.size(); ++side) {
        std::unordered_set<int> seen, part_pins;
        std::vector<int> pending;
        const auto follow = [&](const CompiledGraphEdge& edge) {
            if (edge.from_node_id == plan.field_node_id) part_pins.insert(edge.from_pin_id);
            else if (seen.insert(edge.from_node_id).second) pending.push_back(edge.from_node_id);
        };
        for (const auto& edge : plan.edges)
            if (edge.to_pin_id == node->input_pin_ids[side]) follow(edge);
        while (!pending.empty()) {
            const int at = pending.back();
            pending.pop_back();
            for (const auto& edge : plan.edges)
                if (edge.to_node_id == at) follow(edge);
        }
        for (const auto& part : plan.field_pins)
            if (plan.NodeOf(part) == plan.field_node_id && part_pins.count(part.pin_id) > 0)
                sides[side].push_back(part.name);
    }
    return sides;
}

std::string PartsText(const std::vector<std::string>& parts, const std::string& article) {
    std::string text;
    for (size_t i = 0; i < parts.size(); ++i)
        text += (i == 0 ? "" : i + 1 == parts.size() ? " and " : ", ") + article + parts[i];
    return text;
}

std::array<std::string, 2> PairSideNames(const CompiledGraphPlan& plan) {
    if (!plan.heads.empty()) {
        for (const auto& edge : plan.edges) {
            if (edge.to_pin_id != plan.heads.front().prediction_pin_id) continue;
            const auto sides = PairSideParts(plan, edge.from_node_id);
            if (!sides[0].empty() && !sides[1].empty() && sides[0] != sides[1])
                return {PartsText(sides[0], ""), PartsText(sides[1], "")};
        }
    }
    return {"A", "B"};
}

}  // namespace cyxwiz
