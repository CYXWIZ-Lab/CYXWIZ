#pragma once

#include <cstddef>
#include <exception>
#include <limits>
#include <map>
#include <string>

namespace cyxwiz {

// A window becomes one Arrow column per feature step, one per label
// and two index columns, plus the optional time and segment columns.
struct TimeSeriesWindowDimensions {
    int steps = 12;
    int labels = 1;
    int shift = 1;
    size_t features = 0;
};

inline bool ResolveTimeSeriesWindowDimensions(const std::map<std::string, std::string>& params,
                                               size_t extra_features, TimeSeriesWindowDimensions& out,
                                               std::string& error) {
    const auto present = [&](const char* key) {
        const auto it = params.find(key);
        return it != params.end() && !it->second.empty();
    };
    const auto read = [&](const char* key, int& value) {
        if (!present(key)) return true;
        const auto& text = params.at(key);
        size_t used = 0;
        try {
            value = std::stoi(text, &used);
        } catch (const std::exception&) {
            used = 0;
        }
        if (used == text.size() && value >= 1) return true;
        error = std::string("TimeSeriesWindow: ") + key + " must be an integer >= 1";
        return false;
    };
    TimeSeriesWindowDimensions dims;
    if (!read("input_width", dims.steps) || !read("label_width", dims.labels) || !read("shift", dims.shift))
        return false;
    constexpr size_t limit = (std::numeric_limits<int>::max)();
    const size_t other = static_cast<size_t>(dims.labels) + 2 + present("time_col") + present("segment_col");
    if (other >= limit || extra_features >= (limit - other) / static_cast<size_t>(dims.steps)) {
        error = "TimeSeriesWindow: output column count exceeds the Arrow int32 limit";
        return false;
    }
    dims.features = (extra_features + 1) * static_cast<size_t>(dims.steps);
    out = dims;
    return true;
}

}  // namespace cyxwiz
