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

// A list of numbers is one row. Lists in lists are a batch in the shape that they are nested in,
// up to 8 deep. `shape` is the request's own for the same numbers, in place of that.
NumericInferenceInput ParseNumericInferenceInput(
    const nlohmann::json& value, const std::string& path = "input", const nlohmann::json* shape = nullptr);

}  // namespace cyxwiz
