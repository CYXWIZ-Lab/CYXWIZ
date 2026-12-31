#pragma once

// A run's own measure (run_measure.h) in a JSON file: one value an epoch, null
// for an epoch with nothing to measure (NaN in memory; JSON has no such
// number). A checkpoint and an exported model's training history hold it under
// the measure's key.

#include <nlohmann/json.hpp>

#include <cmath>
#include <limits>
#include <vector>

namespace cyxwiz {

inline nlohmann::json MeasuresToJson(const std::vector<float>& values) {
    nlohmann::json out = nlohmann::json::array();
    for (const float value : values)
        out.push_back(std::isfinite(value) ? nlohmann::json(value) : nlohmann::json(nullptr));
    return out;
}

inline std::vector<float> MeasuresFromJson(const nlohmann::json& values) {
    std::vector<float> out;
    for (const auto& value : values)
        out.push_back(value.is_null() ? std::numeric_limits<float>::quiet_NaN() : value.get<float>());
    return out;
}

}  // namespace cyxwiz
