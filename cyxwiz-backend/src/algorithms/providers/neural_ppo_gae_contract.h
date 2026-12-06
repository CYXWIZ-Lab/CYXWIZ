#pragma once

// The device-resident contract of PPO's advantage calculation (GAE), shared by
// every provider tenant that serves it (the NVIDIA and OpenCL modules): what a
// request must be for their kernels to take it. One copy, so the providers
// cannot drift apart. The layout is documented on NeuralOpRequest
// (neural_provider.h): rewards, values and dones [ppo_steps, copies] with the
// steps fastest, last_values [copies]; batch is the number of copies.

#include "cyxwiz/neural_provider.h"

#include <cstddef>
#include <string>

namespace cyxwiz::ppo_gae_contract {

// The most steps times copies one call takes: the kernels index with int.
inline constexpr size_t kMaxElements = size_t{1} << 26;

// Why the GAE kernels do not take `r`; empty when they do.
inline std::string Error(const NeuralOpRequest& r) {
    if (!r.device_resident) return "ppo_gae runs device-resident only";
    if (r.dtype != DataType::Float32) return "ppo_gae is Float32 only";
    if (r.batch < 1 || r.ppo_steps < 1 || r.batch > kMaxElements / r.ppo_steps)
        return "ppo_gae needs 1 to 2^26 steps x copies";
    return {};
}

}  // namespace cyxwiz::ppo_gae_contract
