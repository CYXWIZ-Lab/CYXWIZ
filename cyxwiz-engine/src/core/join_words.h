#pragma once

#include <cstddef>
#include <string>
#include <vector>

namespace cyxwiz {

// Names in a sentence: "A", "A and B", "A, B and C".
inline std::string JoinWords(const std::vector<std::string>& items) {
    std::string text;
    for (std::size_t i = 0; i < items.size(); ++i) {
        if (i > 0) text += i + 1 == items.size() ? " and " : ", ";
        text += items[i];
    }
    return text;
}

}  // namespace cyxwiz
