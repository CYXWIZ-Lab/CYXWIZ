#pragma once

#include "sequence_length_parameter.h"

#include <cstddef>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace cyxwiz {

struct TensorIndexSelection {
    int dim = 0;  // sample axis, excluding the batch
    std::vector<int> indices;
};

inline TensorIndexSelection ParseTensorIndexSelection(const std::map<std::string, std::string>& params) {
    TensorIndexSelection result;
    if (const auto dim = params.find("dim"); dim != params.end() && !dim->second.empty() &&
        !sequence_parameter::ParseInteger(dim->second, result.dim))
        throw std::invalid_argument("TensorIndexSelect dim must be an integer");

    const auto it = params.find("indices");
    if (it == params.end()) throw std::invalid_argument("TensorIndexSelect requires indices");
    std::string_view list = it->second;
    constexpr auto spaces = " \t\r\n\f\v";
    const auto first = list.find_first_not_of(spaces);
    if (first == std::string_view::npos) throw std::invalid_argument("TensorIndexSelect requires at least one index");
    list = list.substr(first, list.find_last_not_of(spaces) - first + 1);
    if (list.front() == '[' && list.back() == ']') {
        list.remove_prefix(1);
        list.remove_suffix(1);
    }
    for (;;) {
        const auto comma = list.find(',');
        int index = 0;
        if (!sequence_parameter::ParseInteger(list.substr(0, comma), index))
            throw std::invalid_argument("TensorIndexSelect indices must be comma-separated integers");
        result.indices.push_back(index);
        if (comma == std::string_view::npos) break;
        list.remove_prefix(comma + 1);
    }
    return result;
}

inline TensorIndexSelection ResolveTensorIndexSelection(const std::map<std::string, std::string>& params,
                                                       const std::vector<size_t>& input_shape) {
    // TensorShapeModule adds a batch axis and addresses the selected extent with int.
    constexpr auto limit = static_cast<size_t>((std::numeric_limits<int>::max)());
    if (input_shape.empty()) throw std::invalid_argument("TensorIndexSelect requires a known input shape");
    if (input_shape.size() >= limit) throw std::invalid_argument("TensorIndexSelect rank exceeds the native limit");
    auto result = ParseTensorIndexSelection(params);
    const int rank = static_cast<int>(input_shape.size());
    if (result.dim < 0) result.dim += rank;
    if (result.dim < 0 || result.dim >= rank)
        throw std::invalid_argument("TensorIndexSelect dimension is out of range");
    const size_t extent = input_shape[static_cast<size_t>(result.dim)];
    // 0 on the first axis of a sequence: its number of steps is not known
    // (ReadsAnyStepCount), and the batch's own decides.
    const bool any_steps = extent == 0 && result.dim == 0 && rank > 1;
    if ((!extent && !any_steps) || extent > limit || result.indices.size() > limit)
        throw std::invalid_argument("TensorIndexSelect requires a positive extent and count within the native int range");
    if (any_steps) return result;
    const int length = static_cast<int>(extent);
    for (int index : result.indices) {
        if (index < -length || index >= length)
            throw std::invalid_argument("TensorIndexSelect index is out of range");
    }
    return result;
}

}  // namespace cyxwiz
