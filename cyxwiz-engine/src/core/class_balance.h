#pragma once

// Class balancing rules shared by the batcher of a table in memory
// (ArrowDatasetBatcher), of a table on disk (ParquetArrowBatcher, TOFIX157 A3)
// and the order of every other type's rows (RowOrder), so all give each class
// the same number of rows.

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

namespace cyxwiz {

// Rows each class gets from the Data Loader's balance target: "min" the
// smallest class, "median" the median class, a number that many (at least
// 1), anything else the largest class. 0 when there are no classes.
inline size_t BalanceTargetCount(std::vector<size_t> class_counts, const std::string& target) {
    if (class_counts.empty()) return 0;
    std::sort(class_counts.begin(), class_counts.end());
    if (target == "min") return class_counts.front();
    if (target == "median") return class_counts[class_counts.size() / 2];
    if (!target.empty() &&
        std::all_of(target.begin(), target.end(), [](unsigned char ch) { return std::isdigit(ch) != 0; })) {
        size_t count = 0;
        const auto result = std::from_chars(target.data(), target.data() + target.size(), count);
        if (result.ec != std::errc{}) throw std::overflow_error("Class balance target exceeds the row index range");
        return std::max<size_t>(1, count);
    }
    return class_counts.back();
}

// A disk-backed epoch counts rows, while the in-memory batcher also
// needs one representable vector of row indices. Check before multiplying.
inline size_t OversampledRowCount(size_t classes, size_t per_class, size_t limit) {
    if (classes && per_class > limit / classes)
        throw std::overflow_error("Oversampled epoch exceeds the row index range");
    return classes * per_class;
}

}  // namespace cyxwiz
