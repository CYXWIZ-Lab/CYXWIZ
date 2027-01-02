// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <arrayfire.h>

#include <algorithm>

namespace cyxwiz::optimizer_detail {

// Reduce all semantic axes on the device. Squaring large or tiny Float32
// elements first can produce infinity or zero even for representable norms.
// For RMS take the mean before restoring the scale, since the intermediate
// L2 norm can itself exceed Float32.
inline af::array DeviceL2(const af::array& x, bool rms = false) {
    const auto flat = af::flat(x);
    if (flat.elements() == 1) return af::abs(flat);
    const auto peak = (af::max)(af::abs(flat), 0);
    const auto safe_peak = af::select(peak > 0, peak, 1.0);
    const auto unit = flat / af::tile(safe_peak, flat.dims());
    const auto squares = unit * unit;
    return peak * af::sqrt(rms ? af::mean(squares, 0) : af::sum(squares, 0));
}

// The sum of squares in doubles, in which no finite Float32 input overflows.
// A reduction works its input out in full first: in doubles that is twice the
// tensor, so a large one is taken a block at a time. One value, on the device.
inline af::array DeviceSquareSumF64(const af::array& x) {
    constexpr dim_t kBlock = dim_t{1} << 21;  // 16 MiB of doubles
    const af::array flat = af::flat(x);
    const auto square_sum = [](const af::array& values) {
        const af::array wide = values.as(f64);
        return af::sum(wide * wide);
    };
    const dim_t count = flat.elements();
    if (count <= kBlock) return square_sum(flat);
    flat.eval();  // once, not again for every block
    af::array total = af::constant(0.0, 1, f64);
    for (dim_t first = 0; first < count; first += kBlock) {
        const dim_t last = (std::min)(first + kBlock, count) - 1;
        total = total + square_sum(flat(af::seq(static_cast<double>(first), static_cast<double>(last))));
        total.eval();
        // The CPU's queued work holds its block; a GPU's block is free for the next
        if (af::getActiveBackend() == AF_BACKEND_CPU) af::sync();
    }
    return total;
}

}  // namespace cyxwiz::optimizer_detail
