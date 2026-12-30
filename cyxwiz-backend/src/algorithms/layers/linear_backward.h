#pragma once
#include "../arrayfire_matmul.h"

// The debugger can evaluate just one derivative of a saved dense call without
// constructing a new layer (which would consume the training random stream).
namespace cyxwiz::linear_backward {
inline af::array Input(const af::array& upstream, const af::array& weight) {
    return DeviceMatMul(upstream, weight);
}
inline af::array Weight(const af::array& upstream, const af::array& input) {
    return DeviceMatMul(upstream, input, AF_MAT_TRANS, AF_MAT_NONE);
}
inline af::array Bias(const af::array& upstream) {
    return af::flat(af::sum(upstream, 0));
}
} // namespace cyxwiz::linear_backward
