#pragma once

// Bounding values by a scalar the way PyTorch does on every device: a NaN
// stays NaN (torch.clamp, relu, relu6, leaky_relu, hinge losses).
//
// af::max / af::min with a scalar do not agree across devices on a NaN: the
// CPU back end keeps it, while OpenCL and oneAPI on an Intel GPU (ArrayFire
// 3.10, scripts/arrayfire_probes/oneapi_signed_zero) return the bound, so a
// NaN through ReLU became 0 and through Clip became the bound there, hiding a
// diverged run. Use these instead of af::max / af::min whenever one side is a
// scalar bound and the other a value that may hold NaN.

#include <arrayfire.h>

namespace cyxwiz {

// max(values, bound), NaN kept.
inline af::array MaxKeepingNaN(const af::array& values, float bound) {
    return af::select(af::isNaN(values), values, (af::max)(values, bound));
}

// min(values, bound), NaN kept.
inline af::array MinKeepingNaN(const af::array& values, float bound) {
    return af::select(af::isNaN(values), values, (af::min)(values, bound));
}

// min(max(values, lower), upper), NaN kept (torch.clamp). With lower > upper
// every value is upper, as in torch.
inline af::array ClampKeepingNaN(const af::array& values, float lower, float upper) {
    return af::select(af::isNaN(values), values, (af::min)((af::max)(values, lower), upper));
}

}  // namespace cyxwiz
