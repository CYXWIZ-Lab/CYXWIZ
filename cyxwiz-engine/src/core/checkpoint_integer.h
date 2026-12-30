#pragma once

#include <nlohmann/json.hpp>

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace cyxwiz {

// json::get<int>() accepts fractional values and narrows wide integers.
// Check the stored type and range first, including unsigned JSON numbers.
inline int CheckpointInt(const nlohmann::json& object, const char* key, int minimum = 0) {
    const auto& value = object.at(key);
    constexpr int max_value = (std::numeric_limits<int>::max)();
    if (value.is_number_unsigned()) {
        const auto count = value.get<std::uint64_t>();
        if (count <= static_cast<std::uint64_t>(max_value)) return static_cast<int>(count);
    } else if (value.is_number_integer()) {
        const auto count = value.get<std::int64_t>();
        if (minimum <= count && count <= max_value) return static_cast<int>(count);
    }
    throw std::invalid_argument(std::string("checkpoint field '") + key +
                                "' must be an integer in [" + std::to_string(minimum) + ", " +
                                std::to_string(max_value) + "]");
}

}  // namespace cyxwiz
