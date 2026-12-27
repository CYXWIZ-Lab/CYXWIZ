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
