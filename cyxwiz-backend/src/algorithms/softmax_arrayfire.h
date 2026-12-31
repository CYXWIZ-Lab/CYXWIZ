#pragma once

#include <arrayfire.h>

namespace cyxwiz::softmax_detail {

// Broadcast the reduced axis directly. A full-size tile of the maximum,
// denominator or derivative reduction is unnecessary. Use the C API's batch
// flag so this operation never changes the surrounding ArrayFire batch mode.
inline af::array Broadcast(const af::array& x, const af::array& reduced, bool divide) {
    af_array result = nullptr;
    const auto status = divide ? af_div(&result, x.get(), reduced.get(), true)
                               : af_sub(&result, x.get(), reduced.get(), true);
    if (status != AF_SUCCESS)
        throw af::exception("Softmax broadcast", __FILE__, __LINE__, status);
    return af::array(result);
}

inline af::array Probabilities(const af::array& x, int axis) {
    const af::array shifted = Broadcast(x, (af::max)(x, axis), false);
    const af::array exps = af::exp(shifted);
    exps.eval();
    const af::array result = Broadcast(exps, af::sum(exps, axis), true);
    result.eval();
    return result;
}

inline af::array Gradient(const af::array& grad, const af::array& probabilities, int axis) {
    const af::array dot = af::sum(grad * probabilities, axis);
    const af::array result = probabilities * Broadcast(grad, dot, false);
    result.eval();
    return result;
}

} // namespace cyxwiz::softmax_detail
