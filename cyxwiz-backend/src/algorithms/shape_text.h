#pragma once

// A tensor's shape in a message: "[64, 2, 128]".

#include <cstddef>
#include <string>
#include <vector>

namespace cyxwiz {

inline std::string ShapeText(const std::vector<size_t>& shape) {
    std::string text = "[";
    for (size_t i = 0; i < shape.size(); ++i) text += (i ? ", " : "") + std::to_string(shape[i]);
    return text + "]";
}

}  // namespace cyxwiz
