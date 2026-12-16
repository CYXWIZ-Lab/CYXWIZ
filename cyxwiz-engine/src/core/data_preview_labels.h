#pragma once

#include <algorithm>
#include <cstddef>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace cyxwiz {

// Give missing values a display name only after seeing every literal label.
inline std::vector<std::pair<std::string, std::size_t>> SortedPreviewLabelCounts(
    std::map<std::string, std::size_t> counts,
    std::size_t missing_count,
    const std::string& missing_name) {
    std::vector<std::pair<std::string, std::size_t>> result;
    result.reserve(counts.size() + (missing_count != 0));
    if (missing_count != 0) {
        auto name = missing_name;
        for (std::size_t suffix = 2; counts.contains(name); ++suffix) {
            name = missing_name + " (" + std::to_string(suffix) + ")";
        }
        result.emplace_back(std::move(name), missing_count);
    }
    while (!counts.empty()) {
        auto entry = counts.extract(counts.begin());
        result.emplace_back(std::move(entry.key()), entry.mapped());
    }
    std::sort(result.begin(), result.end(), [](const auto& a, const auto& b) {
        return a.second != b.second ? a.second > b.second : a.first < b.first;
    });
    return result;
}

} // namespace cyxwiz
