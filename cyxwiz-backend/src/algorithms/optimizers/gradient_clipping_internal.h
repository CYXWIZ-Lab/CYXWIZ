// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cyxwiz/optimizers/gradient_clipping.h>

namespace cyxwiz::optimizer_detail {

// Public entry points allow Float64 wherever supported. The oracle can
// exercise the Float32 path on a Float64 device by passing false.
CYXWIZ_API float ClipGlobalNorm(std::map<std::string, Tensor>& gradients, float max_norm, bool allow_wide);
CYXWIZ_API Tensor ClipGlobalNormOnDevice(std::map<std::string, Tensor>& gradients, float max_norm, bool allow_wide);

}  // namespace cyxwiz::optimizer_detail
