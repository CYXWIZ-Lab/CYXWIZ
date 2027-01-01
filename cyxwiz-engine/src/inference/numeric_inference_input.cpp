#include "numeric_inference_input.h"

#include <nlohmann/json.hpp>

#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace cyxwiz {
namespace {
using json = nlohmann::json;

constexpr size_t kMostDimensions = 8;

void AppendNumber(const json& value, const std::string& path, std::vector<float>& data) {
    if (value.is_number_integer()) {
        // Both JSON integer types fit Float32's range. Convert directly to
        // avoid rounding twice through double for large integers.
        data.push_back(value.get<float>());
        return;
    }
    if (!value.is_number_float()) {
        throw std::invalid_argument(path + " values must be numeric");
    }
    const double number = value.get<double>();
    if (!std::isfinite(number) || std::abs(number) > std::numeric_limits<float>::max()) {
        throw std::invalid_argument(path + " values must be finite Float32 numbers");
    }
    const float narrowed = static_cast<float>(number);
    if (number != 0.0 && narrowed == 0.0f) {
        throw std::invalid_argument(path + " contains a nonzero value that underflows Float32");
    }
    data.push_back(narrowed);
}

void RequireNonemptyArray(const json& value, const std::string& path) {
    if (!value.is_array() || value.empty()) {
        throw std::invalid_argument(path + " must be a nonempty array");
    }
}
// Reads the lists that are `depth` deep; all of one depth must have one length
void AppendList(const json& value, const std::string& path, size_t depth, NumericInferenceInput& parsed) {
    RequireNonemptyArray(value, path);
    if (depth == parsed.shape.size() && parsed.data.empty()) {
        if (depth == kMostDimensions) {
            throw std::invalid_argument(path + " has more than " + std::to_string(kMostDimensions) + " dimensions");
        }
        parsed.shape.push_back(value.size());
    }
    const bool of_lists = value.front().is_array();
    if (depth >= parsed.shape.size() || value.size() != parsed.shape[depth] ||
        (!of_lists && depth + 1 != parsed.shape.size())) {
        throw std::invalid_argument(path + " rows must have consistent feature dimensions");
    }
    for (const auto& item : value.get_ref<const json::array_t&>()) {
        if (of_lists) AppendList(item, path, depth + 1, parsed);
        else AppendNumber(item, path, parsed.data);
    }
}

std::vector<size_t> ReadShape(const json& shape, size_t numbers) {
    RequireNonemptyArray(shape, "shape");
    if (shape.size() > kMostDimensions) {
        throw std::invalid_argument("shape has more than " + std::to_string(kMostDimensions) + " dimensions");
    }
    std::vector<size_t> dimensions;
    size_t elements = 1;
    for (const auto& item : shape) {
        if (!item.is_number_integer() ||
            (!item.is_number_unsigned() && item.get<int64_t>() <= 0)) {
            throw std::invalid_argument("shape dimensions must be positive integers");
        }
        const uint64_t dimension = item.get<uint64_t>();
        // Bound against the actual buffer before multiplication: this also
        // rejects narrowing and shape-product overflow.
        if (dimension == 0 || dimension > numbers / elements) {
            throw std::invalid_argument("shape element count must match input data");
        }
        elements *= static_cast<size_t>(dimension);
        dimensions.push_back(static_cast<size_t>(dimension));
    }
    if (elements != numbers) {
        throw std::invalid_argument("shape element count must match input data");
    }
    return dimensions;
}
}  // namespace

NumericInferenceInput ParseNumericInferenceInput(const json& value, const std::string& path, const json* shape) {
    NumericInferenceInput parsed;
    if (value.is_array() && !value.empty() && !value.front().is_array()) parsed.data.reserve(value.size());
    AppendList(value, path, 0, parsed);
    if (shape) parsed.shape = ReadShape(*shape, parsed.data.size());
    else if (parsed.shape.size() == 1) parsed.shape.insert(parsed.shape.begin(), 1);
    return parsed;
}
}  // namespace cyxwiz
