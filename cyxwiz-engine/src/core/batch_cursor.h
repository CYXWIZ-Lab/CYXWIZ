// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>

namespace cyxwiz {

// Resume offsets may be much larger than the data. Bound the number of
// full batches before multiplying so a skip can never wrap back to row 0.
constexpr size_t AdvanceBatchCursor(size_t cursor, size_t rows, size_t width, size_t batches) noexcept {
    if (cursor >= rows || !width || batches > (rows - cursor) / width) return rows;
    return cursor + batches * width;
}

constexpr size_t CountBatches(size_t rows, size_t width, bool drop_last) noexcept {
    if (!rows || !width) return 0;
    return drop_last ? rows / width : 1 + (rows - 1) / width;
}

}  // namespace cyxwiz
