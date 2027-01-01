#pragma once

#include "../../core/compiled_node_presentation.h"
#include "../../core/model_parameter_count.h"

namespace cyxwiz {

// A trace can compare counts that differ by one above 2^53. Keep both
// integer values intact, including when replaying a saved debugger trace.
inline std::string ArtifactParameterCount(const nlohmann::json& payload, const char* key) {
    const auto value = payload.find(key);
    if (value == payload.end()) return "unavailable";
    try {
        return FormatParameterCount(ParameterUnsignedInteger(*value, key));
    } catch (const std::invalid_argument&) {
        return "unavailable";
    }
}

}  // namespace cyxwiz
