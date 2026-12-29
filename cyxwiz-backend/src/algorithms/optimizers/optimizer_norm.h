// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <arrayfire.h>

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

}  // namespace cyxwiz::optimizer_detail
