#include "numeric_inference_input.h"

#include <nlohmann/json.hpp>

#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace cyxwiz {
namespace {
using json = nlohmann::json;

void AppendNumber(const json& value, const std::string& path, std::vector<float>& data) {
    if (!value.is_number()) {
        throw std::invalid_argument(path + " values must be numeric");
    }
    const double number = value.get<double>();
    if (!std::isfinite(number) || std::abs(number) > std::numeric_limits<float>::max()) {
        throw std::invalid_argument(path + " values must be finite Float32 numbers");
    }
    // Preserve JSON's direct integer-to-Float32 conversion (avoiding an extra
    // rounding step through double for large integer values).
    data.push_back(value.get<float>());
}

void RequireNonemptyArray(const json& value, const std::string& path) {
    if (!value.is_array() || value.empty()) {
        throw std::invalid_argument(path + " must be a nonempty array");
    }
}
}  // namespace

NumericInferenceInput ParseNumericInferenceRows(const json& value, const std::string& path) {
    RequireNonemptyArray(value, path);
    NumericInferenceInput parsed;
    if (!value.front().is_array()) {
        parsed.data.reserve(value.size());
        for (const auto& item : value) AppendNumber(item, path, parsed.data);
        parsed.shape = {1, parsed.data.size()};
        return parsed;
    }

    const size_t columns = value.front().size();
    if (columns == 0) throw std::invalid_argument(path + " rows cannot be empty");
    for (const auto& row : value) {
        if (!row.is_array() || row.size() != columns) {
            throw std::invalid_argument(path + " rows must have consistent feature dimensions");
        }
        for (const auto& item : row) AppendNumber(item, path, parsed.data);
    }
    parsed.shape = {value.size(), columns};
    return parsed;
}

NumericInferenceInput ParseLegacyNumericInferenceInput(const json& body) {
    if (!body.is_object() || !body.contains("input")) {
        throw std::invalid_argument("Missing 'input' field in request body");
    }
    const auto& input = body.at("input");
    RequireNonemptyArray(input, "input");
    NumericInferenceInput parsed;

    // Walk nested JSON without recursion or silently dropping nonnumeric leaves.
    struct Frame { json::const_iterator next; json::const_iterator end; };
    std::vector<Frame> frames{{input.begin(), input.end()}};
    while (!frames.empty()) {
        auto& frame = frames.back();
        if (frame.next == frame.end) {
            frames.pop_back();
            continue;
        }
        const auto& item = *frame.next++;
        if (item.is_array()) {
            RequireNonemptyArray(item, "input");
            frames.push_back({item.begin(), item.end()});
        } else {
            AppendNumber(item, "input", parsed.data);
        }
    }

    if (!body.contains("shape")) {
        parsed.shape = {1, parsed.data.size()};
        return parsed;
    }
    const auto& shape = body.at("shape");
    RequireNonemptyArray(shape, "shape");
    size_t elements = 1;
    for (const auto& item : shape) {
        if (!item.is_number_integer() ||
            (!item.is_number_unsigned() && item.get<int64_t>() <= 0)) {
            throw std::invalid_argument("shape dimensions must be positive integers");
        }
        const uint64_t dimension = item.get<uint64_t>();
        // Bound against the actual buffer before multiplication: this also
        // rejects narrowing and shape-product overflow.
        if (dimension == 0 || dimension > parsed.data.size() / elements) {
            throw std::invalid_argument("shape element count must match input data");
        }
        elements *= static_cast<size_t>(dimension);
        parsed.shape.push_back(static_cast<size_t>(dimension));
    }
    if (elements != parsed.data.size()) {
        throw std::invalid_argument("shape element count must match input data");
    }
    return parsed;
}
}  // namespace cyxwiz
