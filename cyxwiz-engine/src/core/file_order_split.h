#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>

namespace cyxwiz {

// File-order train and validation endpoints in rows (Arrow/CSR) or
// row groups (Parquet). A zero validation share takes the remainder.
inline std::pair<int64_t, int64_t> FileOrderSplitEnds(int64_t rows, float train, float validation) {
    if (rows < 0 || !std::isfinite(train) || !std::isfinite(validation))
        throw std::invalid_argument("File-order split ratios must be finite and row count non-negative");

    const auto count = [rows](float share) -> int64_t {
        if (share >= 1.f) return rows;
        if (share <= 0.f) return 0;
        // Preserve existing splits such as 10 * 0.7f -> 7. Above 2^24
        // converting the row count to float can invent or lose rows.
        if (rows <= (int64_t{1} << std::numeric_limits<float>::digits))
            return static_cast<int64_t>(static_cast<float>(rows) * share);
        return static_cast<int64_t>(static_cast<double>(rows) * share);
    };
    const auto train_end = count(train);
    const auto held = validation > 0.f ? std::min(count(validation), rows - train_end) : rows - train_end;
    return {train_end, train_end + held};
}

}  // namespace cyxwiz
