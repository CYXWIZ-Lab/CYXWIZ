#pragma once

#include <cstddef>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <string>

namespace cyxwiz::attention_dimensions {

// Check each factor before multiplying. An element count that fits size_t
// can still overflow the byte count when the Float32 tensor is allocated.
inline size_t Elements(std::initializer_list<size_t> shape, const char* name) {
    constexpr size_t limit = (std::numeric_limits<size_t>::max)() / sizeof(float);
    size_t count = 1;
    for (const size_t dim : shape) {
        if (!dim || dim > limit / count)
            throw std::invalid_argument(std::string(name) + " needs positive dimensions fitting a Float32 tensor");
        count *= dim;
    }
    return count;
}

}  // namespace cyxwiz::attention_dimensions
