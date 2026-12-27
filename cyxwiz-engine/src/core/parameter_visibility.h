#pragma once

// Node parameters that follow another parameter of the same node (TOFIX274
// 274.2b2): one that is shown only for some values of it (an event column,
// when the objective is time to event), or that is called something else for
// them (the target column is then the time column). The rules are one table
// here, read by Properties (rows, labels, what is missing), the pipeline's
// required-parameter check and the node reference pages; they are not part of
// ParameterDefinition, which must stay small.

#include "graph_model.h"  // NodeType

#include <map>
#include <string>
#include <vector>

namespace cyxwiz {

// Under one of `values` of the parameter `follows`, `parameter` is shown (and
// under any other value it is not), or, with a `label`, is shown under it (and
// under any other value with the registry's label).
struct ParameterFollowRule {
    gui::NodeType type;
    const char* parameter;
    const char* follows;
    std::vector<std::string> values;
    const char* label;  // nullptr: the rule is about being shown
};

const std::vector<ParameterFollowRule>& ParameterFollowRules();

// False when a rule shows the parameter only for values `parameters` (the
// node's) do not have. A parameter that is not shown is not read, so it is
// never required. A followed parameter that is unset or empty counts as what
// the node registry says it then means (its default).
bool ParameterShownFor(gui::NodeType type, const std::string& parameter,
                       const std::map<std::string, std::string>& parameters);

// When a parameter that is not always there is shown, for the texts of a node
// type (no node, so no values): "Objective is time to event". Empty: always.
std::string ParameterShownWhen(gui::NodeType type, const std::string& parameter);

// `parameters` without the ones not shown: what the node reads.
std::map<std::string, std::string> ShownParameters(gui::NodeType type,
                                                   const std::map<std::string, std::string>& parameters);

// What the parameter is called under the node's current values; empty: the
// registry's label.
std::string ParameterLabelFor(gui::NodeType type, const std::string& parameter,
                              const std::map<std::string, std::string>& parameters);

}  // namespace cyxwiz
