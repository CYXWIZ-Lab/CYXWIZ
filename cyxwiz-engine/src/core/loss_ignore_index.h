#pragma once

#include <stdexcept>
#include <string>
#include <string_view>

namespace cyxwiz {

// A malformed padding ID must never silently hide a real class. Keep
// decimal signs, surrounding whitespace and leading zeros from saved graphs.
inline int ParseLossIgnoreIndex(const std::string& text, std::string_view key = "ignore_index") {
    try {
        size_t consumed = 0;
        const int value = std::stoi(text, &consumed, 10);
        if (text.find_first_not_of(" \t\r\n\f\v", consumed) == std::string::npos) return value;
    } catch (const std::invalid_argument&) {
    } catch (const std::out_of_range&) {
    }
    throw std::invalid_argument(std::string(key) + " must be a signed 32-bit integer");
}

}  // namespace cyxwiz
