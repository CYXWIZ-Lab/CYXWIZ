#pragma once

#include <cmath>
#include <limits>

namespace cyxwiz::optimizer_detail {

// Scheduler and graph settings are doubles, but optimizer kernels consume
// Float32. An explicit zero is valid. A nonzero value must survive narrowing.
inline bool ValidNonNegative(double value) {
    return std::isfinite(value) && value >= 0.0 && value <= (std::numeric_limits<float>::max)() &&
           (value == 0.0 || static_cast<float>(value) > 0.0f);
}

}  // namespace cyxwiz::optimizer_detail
