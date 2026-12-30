#pragma once

#include "cyxwiz/loss.h"
#include "cyxwiz/tensor.h"
#include "../arrayfire_backend_utils.h"

#include <vector>

#include <arrayfire.h>
#include <af/internal.h>

namespace cyxwiz {
namespace loss_detail {

void ValidateFloat32Pair(const Tensor& predictions, const Tensor& targets, const char* name);

// One ArrayFire path (the CPU is ArrayFire's CPU backend): a device error is
// reported, not hidden behind host loops.
[[noreturn]] void ThrowLossDeviceError(const char* operation_name, const af::exception& error);

af::array TensorToAf(const Tensor& t);
Tensor AfToTensor(const af::array& arr);
Tensor AfToTensor(const af::array& arr,
                  const std::vector<size_t>& semantic_shape);
af::array ApplyReduction(const af::array& loss, Reduction reduction);
// Observe the existing scalar reduction only when sample tracing is armed.
af::array ReduceAndTrace(const Loss* owner, const char* kind, const af::array& terms, Reduction reduction);
void TraceRows(const Loss* owner, const char* kind, const af::array& terms,
               const af::array* mask, const af::array& reduced, Reduction reduction) noexcept;
af::array StableSoftmax(const af::array& x, int axis = 0);
af::array SignLike(const af::array& x);

// The same device buffer (not just equal values): Backward reuses what Forward
// worked out only for the arrays it was computed from. The cache holds those
// arrays, so their buffers cannot be recycled meanwhile.
inline bool SameDeviceBuffer(const af::array& a, const af::array& b) {
    // Views can have the same backing allocation and shape while addressing
    // different rows. Include the view's starting element and layout.
    return a.dims() == b.dims() && a.type() == b.type() && af::getRawPtr(a) == af::getRawPtr(b) &&
           af::getOffset(a) == af::getOffset(b) && af::getStrides(a) == af::getStrides(b);
}

} // namespace loss_detail
} // namespace cyxwiz
