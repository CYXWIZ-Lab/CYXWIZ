#pragma once

#include <nlohmann/json.hpp>

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace cyxwiz {

// Stored tensor elements, independent of the tensor dtype and host pointer width.
inline uint64_t CheckedParameterSum(uint64_t total, uint64_t count) {
    if (count > (std::numeric_limits<uint64_t>::max)() - total)
        throw std::overflow_error("Model parameter count exceeds uint64 range");
    return total + count;
}

inline uint64_t CheckedParameterProduct(uint64_t a, uint64_t b) {
    if (a && b > (std::numeric_limits<uint64_t>::max)() / a)
        throw std::overflow_error("Model parameter shape exceeds uint64 range");
    return a * b;
}

inline uint64_t ParameterUnsignedInteger(const nlohmann::json& value, const char* field) {
    // JSON can represent a nonnegative number as either signed or unsigned.
    // Read unsigned first so values above INT64_MAX never pass through int64_t.
    if (value.is_number_unsigned()) return value.get<uint64_t>();
    if (value.is_number_integer()) {
        const auto count = value.get<int64_t>();
        if (count >= 0) return static_cast<uint64_t>(count);
    }
    throw std::invalid_argument(std::string(field) + " must be a nonnegative integer in uint64 range");
}

inline uint64_t ReadParameterCount(const nlohmann::json& object, const char* key) {
    if (!object.is_object()) throw std::invalid_argument("Expected a model metadata object");
    const auto field = object.find(key);
    // Older manifests may omit the count. A present but invalid field is an error.
    return field == object.end() ? 0 : ParameterUnsignedInteger(*field, key);
}

inline std::vector<int64_t> ReadParameterShape(const nlohmann::json& shape) {
    if (!shape.is_array()) throw std::invalid_argument("Expected an array of tensor dimensions");
    std::vector<int64_t> result;
    result.reserve(shape.size());
    for (const auto& axis : shape) {
        const auto dim = ParameterUnsignedInteger(axis, "Tensor dimension");
        if (dim > static_cast<uint64_t>((std::numeric_limits<int64_t>::max)()))
            throw std::invalid_argument("Tensor dimension exceeds int64 range");
        result.push_back(static_cast<int64_t>(dim));
    }
    return result;
}

}  // namespace cyxwiz
