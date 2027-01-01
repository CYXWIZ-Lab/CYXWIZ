#pragma once

#include <charconv>
#include <cstddef>
#include <string_view>
#include <vector>

namespace cyxwiz {

// Data Input stores a list of unsigned dimensions. An empty list means
// the dataset supplies the shape. Parse directly into size_t on every ABI.
inline bool ParseDataInputShape(std::string_view text, std::vector<size_t>& shape) {
    const auto trim = [](std::string_view s) {
        const auto start = s.find_first_not_of(" \t\r\n");
        if (start == std::string_view::npos) return std::string_view{};
        return s.substr(start, s.find_last_not_of(" \t\r\n") - start + 1);
    };
    text = trim(text);
    if (text.size() >= 2 && text.front() == '[' && text.back() == ']')
        text = trim(text.substr(1, text.size() - 2));
    if (text.empty()) return true;
    for (;;) {
        const auto comma = text.find(',');
        const auto token = trim(text.substr(0, comma));
        if (token.empty()) return false;
        size_t dimension = 0;
        const auto* end = token.data() + token.size();
        const auto parsed = std::from_chars(token.data(), end, dimension);
        if (parsed.ec != std::errc{} || parsed.ptr != end) return false;
        shape.push_back(dimension);
        if (comma == std::string_view::npos) return true;
        text.remove_prefix(comma + 1);
    }
}

}  // namespace cyxwiz
