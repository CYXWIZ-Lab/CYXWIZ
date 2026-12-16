#pragma once

// The OpenCL provider's small-network ceiling: an MlpForward or MlpBackward
// call whose work is above the ceiling stays on ArrayFire, where the
// provider measured slower (its kernels sum each gradient over the rows in
// order, and their time grows with rows times weights while ArrayFire's
// stays nearly flat). A rule of its own, beside the small-network contract
// (neural_mlp_contract.h), so it is tested without an OpenCL device. The
// ceiling's value is the provider module's (OpenclProviderMlpCeilingWork).
//
// The work of a call is its rows times the sum over its networks and their
// layers of inputs times units. It does not depend on the op, so a forward
// and the backward of the same shape get the same answer (a trainer runs
// both on one path), and it grows with the rows, so a call the ceiling takes
// at a run's largest rows is taken at fewer (a short last minibatch).

#include "cyxwiz/neural_provider.h"

#include <cstddef>
#include <string>

namespace cyxwiz::opencl_mlp_ceiling {

// Rows times the sum over the request's networks and layers of inputs x units
inline size_t Work(const NeuralOpRequest& r) {
    size_t weights = 0;
    for (size_t l = 0; l < r.mlp_layers && l < NeuralOpRequest::kMaxMlpLayers; ++l)
        weights += r.mlp_widths[l] * r.mlp_widths[l + 1];
    if (r.mlp_networks == 2)
        for (size_t l = 0; l < r.mlp2_layers && l < NeuralOpRequest::kMaxMlpLayers; ++l)
            weights += r.mlp2_widths[l] * r.mlp2_widths[l + 1];
    return r.batch * weights;
}

// 5000000 as "5,000,000"
inline std::string Grouped(size_t n) {
    std::string digits = std::to_string(n);
    for (size_t at = digits.size(); at > 3; at -= 3) digits.insert(at - 3, ",");
    return digits;
}

// Whether the provider declines `r` for its size: true, with `capability`
// declined for OpenclProviderAboveRetentionCeiling and the work, the ceiling
// and the measurements in its detail, when Work(r) is above `ceiling_work`;
// false, `capability` untouched, at or under it (a ceiling of 0 declines
// nothing). `r` has passed the small-network contract.
inline bool Declines(const NeuralOpRequest& r, size_t ceiling_work, NeuralCapability& capability) {
    if (ceiling_work == 0) return false;
    const size_t work = Work(r);
    if (work <= ceiling_work) return false;
    capability.supported = false;
    capability.reason = BackendFallbackReason::OpenclProviderAboveRetentionCeiling;
    capability.detail = "this call is " + Grouped(work) + " rows x weights; above " + Grouped(ceiling_work) +
                        " the provider is slower than ArrayFire (measured 0.3x to 0.9x on an Intel Iris Xe), so it "
                        "stays on ArrayFire";
    return true;
}

}  // namespace cyxwiz::opencl_mlp_ceiling
