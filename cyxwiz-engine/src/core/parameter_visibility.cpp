#include "parameter_visibility.h"

#include "node_metadata_registry.h"

#include <algorithm>

namespace cyxwiz {

namespace {

// The value the node has for `name`: its own, or what the registry says a node
// without one means.
std::string ValueOf(gui::NodeType type, const std::string& name,
                    const std::map<std::string, std::string>& parameters) {
    if (const auto it = parameters.find(name); it != parameters.end() && !it->second.empty()) return it->second;
    auto& registry = NodeMetadataRegistry::Instance();
    registry.Initialize();
    const NodeMetadata* metadata = registry.GetMetadata(type);
    if (!metadata) return {};
    for (const auto& definition : metadata->parameters)
        if (definition.name == name)
            return definition.absent_value.empty() ? definition.default_value : definition.absent_value;
    return {};
}

bool Applies(const ParameterFollowRule& rule, const std::map<std::string, std::string>& parameters) {
    const std::string value = ValueOf(rule.type, rule.follows, parameters);
    return std::find(rule.values.begin(), rule.values.end(), value) != rule.values.end();
}

}  // namespace

const std::vector<ParameterFollowRule>& ParameterFollowRules() {
    static const std::vector<ParameterFollowRule> kRules = {
        {gui::NodeType::GradientBoostingClassifier, "event_column", "objective", {"time_to_event"}, nullptr},
        {gui::NodeType::GradientBoostingClassifier, "min_child_weight", "objective", {"time_to_event"}, nullptr},
        {gui::NodeType::GradientBoostingClassifier, "target_col", "objective", {"time_to_event"}, "Time column"},
        {gui::NodeType::GradientBoostingClassifier, "prediction_col", "objective", {"time_to_event"}, "Risk column"},
    };
    return kRules;
}

bool ParameterShownFor(gui::NodeType type, const std::string& parameter,
                       const std::map<std::string, std::string>& parameters) {
    for (const auto& rule : ParameterFollowRules())
        if (rule.type == type && !rule.label && parameter == rule.parameter && !Applies(rule, parameters)) return false;
    return true;
}

std::string ParameterShownWhen(gui::NodeType type, const std::string& parameter) {
    auto& registry = NodeMetadataRegistry::Instance();
    registry.Initialize();
    const NodeMetadata* metadata = registry.GetMetadata(type);
    for (const auto& rule : ParameterFollowRules()) {
        if (rule.type != type || rule.label || parameter != rule.parameter || !metadata) continue;
        for (const auto& leader : metadata->parameters) {
            if (leader.name != rule.follows) continue;
            std::string choices;
            for (const auto& value : rule.values) {
                const auto at = std::find(leader.enum_values.begin(), leader.enum_values.end(), value) - leader.enum_values.begin();
                const bool named = static_cast<size_t>(at) < leader.enum_labels.size();
                choices += (choices.empty() ? "" : " or ") + (named ? leader.enum_labels[static_cast<size_t>(at)] : value);
            }
            return (leader.display_name.empty() ? leader.name : leader.display_name) + " is " + choices;
        }
    }
    return {};
}

std::map<std::string, std::string> ShownParameters(gui::NodeType type,
                                                   const std::map<std::string, std::string>& parameters) {
    auto shown = parameters;
    for (const auto& rule : ParameterFollowRules())
        if (rule.type == type && !ParameterShownFor(type, rule.parameter, parameters)) shown.erase(rule.parameter);
    return shown;
}

std::string ParameterLabelFor(gui::NodeType type, const std::string& parameter,
                              const std::map<std::string, std::string>& parameters) {
    for (const auto& rule : ParameterFollowRules())
        if (rule.type == type && rule.label && parameter == rule.parameter && Applies(rule, parameters)) return rule.label;
    return {};
}

}  // namespace cyxwiz
