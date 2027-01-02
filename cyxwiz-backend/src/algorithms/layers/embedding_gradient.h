#pragma once

#include "../arrayfire_indexed.h"

namespace cyxwiz::detail {

// Valid token ids are in [0, vocabulary). Stable low-to-high bit partitions
// avoid the oneAPI 3.10 sort-by-key compiler stall. Only the integer vectors
// move on each pass. Gather the wide gradient rows once after sorting.
inline void RadixOrderEmbeddingIds(af::array& keys, af::array& order, int vocabulary) {
    order = af::range(keys.dims(), 0, u32);
    for (unsigned bit = 1; bit < static_cast<unsigned>(vocabulary); bit <<= 1) {
        const af::array set = (keys & static_cast<int>(bit)) != 0;
        const af::array high = af::where(set);
        if (high.elements() == 0 || high.elements() == keys.elements()) {
            continue;
        }
        const af::array permutation = af::join(0, af::where(!set), high);
        keys = af::lookup(keys, permutation, 0);
        order = af::lookup(order, permutation, 0);
    }
}

// Write the sum for each touched row of a zero-initialized weight gradient.
inline void ScatterEmbeddingGradient(af::array& dw, const af::array& ids,
                                     const af::array& grad, int padding_idx) {
    const int vocabulary = static_cast<int>(dw.dims(0));
    const af::array valid = (ids >= 0) && (ids < vocabulary) && (ids != padding_idx);
    // Keep the oneAPI route on the compacted, stable radix path. Small
    // batches on the other backends skip prefix scans and both gathers.
    const bool oneapi = af::getActiveBackend() == AF_BACKEND_ONEAPI;
    constexpr dim_t max_masked_rows = 4096;
    constexpr size_t max_masked_bytes = 1024 * 1024;
    af::array keys, token_rows;
    if (!oneapi && ids.elements() <= max_masked_rows && grad.bytes() <= max_masked_bytes) {
        keys = af::select(valid, ids, 0.0);
        // Select exact zeros even for NaN/Inf padding gradients. A valid
        // row zero still contributes its full gradient.
        token_rows = af::select(af::tile(valid, af::dim4(1, grad.dims(1))), grad, 0.0);
    } else {
        const af::array rows = af::where(valid);
        if (rows.elements() == 0) return;
        keys = ids(rows);
        token_rows = af::lookup(grad, rows, 0);
    }
    if (keys.elements() == 1) {
        // sumByKey needs a key vector.
        dw(keys, af::span) = token_rows;
        return;
    }

    af::array order;
    if (oneapi) {
        RadixOrderEmbeddingIds(keys, order, vocabulary);
    } else {
        af::array sorted;
        SortWithIndex(sorted, order, keys, 0, true);
        keys = sorted;
    }
    af::array unique_keys, sums;
    af::sumByKey(unique_keys, sums, keys, af::lookup(token_rows, order, 0), 0);
    dw(unique_keys, af::span) = sums;
}

}  // namespace cyxwiz::detail
