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
    const af::array rows = af::where(valid);
    if (rows.elements() == 0) {
        return;
    }
    af::array keys = ids(rows);
    const af::array token_rows = af::lookup(grad, rows, 0);
    if (rows.elements() == 1) {
        // sumByKey needs a key vector.
        dw(keys, af::span) = token_rows;
        return;
    }

    af::array order;
    if (af::getActiveBackend() == AF_BACKEND_ONEAPI) {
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
