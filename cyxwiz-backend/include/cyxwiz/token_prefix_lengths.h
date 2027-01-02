// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "tensor.h"

#include <arrayfire.h>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace cyxwiz {

// Count tokens before the first pad, using the word column for paired
// [words, POS] inputs. An empty row reads as one step, as in the batcher.
inline Tensor TokenPrefixLengths(const Tensor& ids, int64_t pad_id) {
    const auto& shape = ids.Shape();
    if (shape.size() != 2 && !(shape.size() == 3 && shape[2] == 2))
        throw std::invalid_argument("token lengths: the ids must be [rows, steps] or [rows, steps, 2] (words + POS)");
    const size_t columns = shape.size() == 3 ? 2 : 1;
    if (!shape[0] || !shape[1] || shape[1] > (std::numeric_limits<int32_t>::max)() / columns / shape[0])
        throw std::invalid_argument("token lengths: expected a nonempty, indexable batch of steps");
    af::array words = ids.GetSemanticArray();
    if (shape.size() == 3) words = words(af::span, af::span, 0);
    const af::array real = (words != static_cast<double>(pad_id)).as(s32);
    af::array lengths = af::sum(af::scan(real, 1, AF_BINARY_MUL), 1);
    // An integer second argument selects a reduction axis. Use the
    // scalar overload to clamp each row, including an entirely padded row.
    lengths = af::max(lengths, 1.0).as(s32);
    return Tensor::FromSemanticArray(af::moddims(lengths, static_cast<dim_t>(shape[0])), {shape[0]});
}

}  // namespace cyxwiz
