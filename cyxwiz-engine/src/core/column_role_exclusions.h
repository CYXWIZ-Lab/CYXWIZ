#pragma once

#include "graph_model.h"

#include <nlohmann/json.hpp>
#include <string>
#include <utility>
#include <vector>

namespace cyxwiz {

// The columns a Data Input's roles keep out of the features (TOFIX129 D7a
// G1, `column_roles` {"column": "id" | "group" | "weight" | "ignore" | ...}
// written by Explore > Profile; dataset_contract.h IsFeatureRole), with
// their role, the label never among them. *readable false when column_roles
// is set but not a JSON object (then none are kept out).
inline std::vector<std::pair<std::string, std::string>> RoleKeptOutColumns(
    const gui::MLNode& data_input, const std::string& label, bool* readable) {
    std::vector<std::pair<std::string, std::string>> kept_out;
    if (readable) *readable = true;
    const auto roles = data_input.parameters.find("column_roles");
    if (roles == data_input.parameters.end() || roles->second.empty()) return kept_out;
    const auto parsed = nlohmann::json::parse(roles->second, nullptr, false);
    if (!parsed.is_object()) {
        if (readable) *readable = false;
        return kept_out;
    }
    for (const auto& [column, role] : parsed.items()) {
        if (!role.is_string() || (!label.empty() && column == label)) continue;  // a column can have no name
        const std::string id = role.get<std::string>();
        if (id == "id" || id == "group" || id == "weight" || id == "ignore") kept_out.emplace_back(column, id);
    }
    return kept_out;
}

}  // namespace cyxwiz
