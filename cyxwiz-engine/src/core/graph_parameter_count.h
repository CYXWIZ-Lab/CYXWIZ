#pragma once

#include "model_parameter_count.h"

#include <algorithm>
#include <cstddef>
#include <map>

namespace cyxwiz {

// Live graph estimates use signed counts. A scalar has one element and a
// zero axis makes the whole tensor empty, even after very large axes.
inline long long GraphParameterCount(const std::vector<size_t>& shape) {
    if (std::find(shape.begin(), shape.end(), 0) != shape.end()) return 0;
    uint64_t count = 1;
    for (size_t axis : shape) count = CheckedParameterProduct(count, axis);
    if (count > static_cast<uint64_t>((std::numeric_limits<long long>::max)()))
        throw std::overflow_error("Parameter shape exceeds the live graph count range");
    return static_cast<long long>(count);
}

// The compile report uses -1 for an unavailable aggregate.
inline long long GraphParameterTotal(const std::map<size_t, long long>& layers) {
    long long total = 0;
    for (const auto& [layer, count] : layers) {
        if (count < 0 || count > (std::numeric_limits<long long>::max)() - total) return -1;
        total += count;
    }
    return total;
}

}  // namespace cyxwiz
