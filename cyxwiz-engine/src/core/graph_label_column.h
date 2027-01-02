#pragma once

#include "graph_model.h"

#include <sstream>

namespace cyxwiz {

// The compiler reads the prepared schema. Partitioning reads the source
// schema before transforms fit. Both must start with the same declarations.
inline std::string TrimColumnName(const std::string& name) {
    const auto first = name.find_first_not_of(" \t\r\n\f\v");
    if (first == std::string::npos) return {};
    return name.substr(first, name.find_last_not_of(" \t\r\n\f\v") - first + 1);
}

inline std::string DeclaredColumn(const gui::MLNode& node, const char* key) {
    const auto it = node.parameters.find(key);
    return it == node.parameters.end() ? std::string{} : TrimColumnName(it->second);
}

// A column chosen on a Data Input is named as its data names it: the header
// "x, y" of a CSV gives a column " y".
inline std::string ChosenColumn(const gui::MLNode& input, const char* key) {
    const auto it = input.parameters.find(key);
    return it == input.parameters.end() || TrimColumnName(it->second).empty() ? std::string{} : it->second;
}

inline std::string DataInputLabelColumn(const gui::MLNode& input) {
    auto label = ChosenColumn(input, "label_column");
    const auto category = input.parameters.find("file_category");
    if (label.empty() && category != input.parameters.end() && category->second == "text")
        label = ChosenColumn(input, "text_label_column");
    return label;
}

inline std::map<std::string, std::string> ParseRenameMapping(const std::map<std::string, std::string>& parameters) {
    auto rename_map_it = parameters.find("rename_map");
    auto mapping_it = parameters.find("mapping");
    const std::string mapping =
        (mapping_it != parameters.end() && !mapping_it->second.empty())
            ? mapping_it->second
            : ((rename_map_it != parameters.end()) ? rename_map_it->second : "");
    std::map<std::string, std::string> result;
    std::stringstream pairs(mapping);
    std::string pair;
    while (std::getline(pairs, pair, ',')) {
        std::stringstream semicolon_pairs(pair);
        std::string semicolon_pair;
        while (std::getline(semicolon_pairs, semicolon_pair, ';')) {
            const auto delimiter = semicolon_pair.find(':');
            if (delimiter == std::string::npos) {
                continue;
            }
            const std::string old_name = TrimColumnName(semicolon_pair.substr(0, delimiter));
            const std::string new_name = TrimColumnName(semicolon_pair.substr(delimiter + 1));
            if (!old_name.empty() && !new_name.empty()) {
                result[old_name] = new_name;
            }
        }
    }
    return result;
}

}  // namespace cyxwiz
