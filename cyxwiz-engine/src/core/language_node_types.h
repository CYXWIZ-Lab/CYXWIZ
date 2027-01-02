#pragma once
#include "graph_model.h"
#include <string_view>

namespace cyxwiz::language_graph {
// Stable role names also identify pre-native 286.7 graphs and saved run signatures.
constexpr std::string_view Role(gui::NodeType type) {
    switch (type) {
        case gui::NodeType::LanguagePrompts: return "Prompts";
        case gui::NodeType::LanguagePolicy: return "Policy";
        case gui::NodeType::LanguageReference: return "Reference";
        case gui::NodeType::LanguageScorer: return "Scorer";
        case gui::NodeType::LanguageRollouts: return "Rollouts";
        case gui::NodeType::LanguageAdam: return "Adam";
        case gui::NodeType::LanguagePPO: return "PPO";
        case gui::NodeType::LanguageGRPO: return "GRPO";
        case gui::NodeType::LanguagePairs: return "Pairs";
        case gui::NodeType::LanguageFitReward: return "FitReward";
        case gui::NodeType::LanguageOutput: return "Output";
        default: return {};
    }
}
constexpr gui::NodeType TypeForRole(std::string_view role) {
    for (int i = int(gui::NodeType::LanguagePrompts); i <= int(gui::NodeType::LanguageOutput); ++i)
        if (Role(static_cast<gui::NodeType>(i)) == role) return static_cast<gui::NodeType>(i);
    return gui::NodeType::Unknown;
}
}  // namespace cyxwiz::language_graph
