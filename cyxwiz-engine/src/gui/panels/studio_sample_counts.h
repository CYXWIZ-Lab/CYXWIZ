#pragma once

#include <nlohmann/json.hpp>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>

namespace cyxwiz::studio_counts {

using Count = std::optional<std::uint64_t>;

// SmokeRun writes integer counts. Accept legacy whole-valued floats only
// within the consecutive integer range of a double.
inline Count Read(const nlohmann::json& payload, const char* key, Count missing = {}) {
    const auto it = payload.find(key);
    if (it == payload.end()) return missing;
    if (it->is_number_unsigned()) return it->get<std::uint64_t>();
    if (it->is_number_integer()) {
        const auto value = it->get<std::int64_t>();
        if (value >= 0) return static_cast<std::uint64_t>(value);
    } else if (it->is_number_float()) {
        const double value = it->get<double>();
        if (value >= 0 && value <= 9007199254740991. && std::trunc(value) == value)
            return static_cast<std::uint64_t>(value);
    }
    return {};
}

inline Count Add(Count a, Count b) {
    if (!a || !b || *b > (std::numeric_limits<std::uint64_t>::max)() - *a) return {};
    return *a + *b;
}

} // namespace cyxwiz::studio_counts
