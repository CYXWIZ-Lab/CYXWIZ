#pragma once

// The layout Paired Embeddings hands to the Matching Pairs Loss, and the
// gradient that comes back: [N, 2, K], each row's two sides one after the other.

#include <arrayfire.h>

namespace cyxwiz {

// Side 0 (P, from A) or 1 (Q, from B) of every row, as [N, K].
inline af::array PairSide(const af::array& pairs, int side) {
    return af::moddims(pairs(af::span, side, af::span), pairs.dims(0), pairs.dims(2));
}

// [N, 2, K] from the two sides, [N, K] each; evaluated.
inline af::array JoinPairSides(const af::array& p, const af::array& q) {
    const dim_t rows = p.dims(0), columns = p.dims(1);
    af::array pairs = af::join(1, af::moddims(p, rows, 1, columns), af::moddims(q, rows, 1, columns));
    pairs.eval();
    return pairs;
}

}  // namespace cyxwiz
