#pragma once

#include <nlohmann/json_fwd.hpp>

#include <cstddef>
#include <string>
#include <vector>

namespace cyxwiz {

// Validated host ingress. A caller may construct a Float32 Tensor only after
// parsing succeeds; shape's product always equals data.size().
struct NumericInferenceInput {
    std::vector<float> data;
    std::vector<size_t> shape;
};

// One numeric row or a rectangular, nonempty batch of numeric rows.
NumericInferenceInput ParseNumericInferenceRows(
    const nlohmann::json& value, const std::string& path = "input");

// The legacy /predict contract flattens nested arrays and accepts an optional
// explicit shape. Without shape it retains the historical [1, element_count].
NumericInferenceInput ParseLegacyNumericInferenceInput(const nlohmann::json& body);

}  // namespace cyxwiz
