#pragma once

#include <arrayfire.h>

namespace cyxwiz::attention_detail {

// Causal and incremental attention use the same exact exclusion rule.
inline af::array CausalExclusions(dim_t queries, dim_t keys, dim_t offset, int window) {
    const af::dim4 grid(queries, keys);
    const af::array query = af::range(grid, 0, s32) + static_cast<int>(offset);
    const af::array key = af::range(grid, 1, s32);
    af::array hidden = key > query;
    if (window > 0) hidden = hidden || (query - key >= window);
    return hidden;
}

} // namespace cyxwiz::attention_detail
