#pragma once

#include <charconv>
#include <cstddef>
#include <limits>
#include <string_view>

namespace cyxwiz::sequence_parameter {

inline constexpr int kTokenizerLength = 256;

// Saved decimal fields may include whitespace, a sign and leading zeros.
// Callers decide whether a missing field or a zero requests a default.
inline bool ParseInteger(std::string_view text, int& out) {
    constexpr auto whitespace = " \t\r\n\f\v";
    const auto first = text.find_first_not_of(whitespace);
    if (first == std::string_view::npos) return false;
    text = text.substr(first, text.find_last_not_of(whitespace) - first + 1);
    if (text.front() == '+') {
        text.remove_prefix(1);
        if (text.empty() || text.front() == '-') return false;
    }
    int value = 0;
    const auto* end = text.data() + text.size();
    const auto parsed = std::from_chars(text.data(), end, value);
    if (parsed.ec != std::errc{} || parsed.ptr != end) return false;
    out = value;
    return true;
}

// Arrow addresses columns with int. Widen before adding a possible y column.
inline constexpr std::size_t TokenColumns(int length, bool labelled) {
    return static_cast<std::size_t>(length) + static_cast<std::size_t>(labelled);
}

inline constexpr bool FitsArrowColumns(int length, bool labelled) {
    return TokenColumns(length, labelled) <= static_cast<std::size_t>((std::numeric_limits<int>::max)());
}

}  // namespace cyxwiz::sequence_parameter
