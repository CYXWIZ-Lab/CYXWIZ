#pragma once

// The OpenCL provider's own Conv2D limits, beside the contract every tenant
// shares (neural_conv2d_contract.h): what its direct kernels take
// (opencl_cell_provider.cpp, kConvKernelSource) and where its backward stays
// on ArrayFire. A rule of its own, a function of the request, so it is tested
// without an OpenCL device. The provider's QueryCapability applies it after
// the contract; a request it declines runs on ArrayFire.

#include "cyxwiz/neural_provider.h"
#include "neural_conv2d_contract.h"
#include "opencl_mlp_ceiling.h"

#include <cstddef>
#include <limits>
#include <string>
#include <utility>

namespace cyxwiz::opencl_conv2d_limits {

// The largest kernel side. The forward and the input gradient stage the
// weights of a block of channels in local memory, CONV_TC (8) channels x k*k
// each, within 2,048 floats (8 KB, a quarter of the 32 KB of local memory
// every OpenCL 1.2 device has). One channel fits that budget up to k = 16
// (16 * 16 * 8 = 2,048). A larger side would stage one channel past it: it
// runs only where the device has the local memory (k up to 32 on a 32 KB
// device, about 38 on a GTX 1050 Ti's 48 KB) and fails at run time where it
// does not, so it is declined here instead. Both ops, so a shape runs on one
// path whole.
inline constexpr size_t kLargestKernelSide = 16;

// The most multiply-adds one kernel launch may hold, so that no launch comes
// near the ~2 s after which Windows resets a GPU that does not answer (TDR).
// Each of the forward's launch and the backward's input-gradient and
// weight-gradient launches does about the call's K x P x N x Cout
// multiply-adds (K = k*k*Cin, P the output pixels, N the batch), so the bound
// is on that product. Measured rates: the forward ~71G multiply-adds/s on an
// Intel Iris Xe (157M in ~2.2 ms) and ~105G/s on a GTX 1050 Ti (157M in
// 1.5 ms); the backward is slower: on the GTX 1050 Ti the 5 x 5 kernel's
// backward (3 -> 16 channels at 64 x 64, batch 32) takes ~13.2 ms for its two
// 157M launches, so ~12G/s even if one launch took all of it. At 4G a launch
// then takes ~0.33 s at that slowest rate (6x under 2 s) and ~56 ms for the
// Iris Xe's forward. The Iris Xe's slowest backward measured is the 3 -> 16
// channel shape at 64 x 64, batch 32: ~8.7 ms for two 57M launches, ~6.5G/s
// if one launch took all of it, so ~0.6 s at 4G (3x under 2 s). 10G,
// the first estimate, would leave the slowest launch measured at ~0.8 s.
// Real layers stay under it (a batch of 32 of 64 -> 64 channels at 56 x 56 is
// 3.7G); a call above it runs on ArrayFire.
inline constexpr size_t kLaunchWorkBound = size_t{4'000'000'000};

// The backward's ceiling on the weights, k*k*Cin*Cout. Measured forward +
// backward against ArrayFire's OpenCL path, with the batch at 32 to 64: on a
// GTX 1050 Ti the provider wins up to 4,608 weights (1.1x to 1.3x at
// 16 -> 32 channels, 32 x 32) and loses above (0.7x at 18,432, 32 -> 64
// channels at 16 x 16; 0.8x to 0.9x at 36,864, 64 -> 64 at 8 x 8), where its
// weight gradient sums every pixel for each weight; an Intel Iris Xe wins every
// shape (1.3x to 13x). The forward wins everywhere (1.3x to 19x), so only the
// backward stays on ArrayFire above the ceiling. Decided between the two
// devices' crossovers.
inline constexpr size_t kBackwardCeilingWeights = 8192;

// a * b, or the largest size_t when it overflows
inline size_t SaturatingProduct(size_t a, size_t b) {
    if (a != 0 && b > std::numeric_limits<size_t>::max() / a) return std::numeric_limits<size_t>::max();
    return a * b;
}

// The multiply-adds of one of the call's launches: K x P x N x Cout
inline size_t LaunchWork(const NeuralOpRequest& r) {
    const conv2d_contract::Geometry g = conv2d_contract::GeometryOf(r);
    return SaturatingProduct(SaturatingProduct(SaturatingProduct(g.K, g.P), static_cast<size_t>(g.N)),
                             static_cast<size_t>(g.Cout));
}

// Whether the provider declines `r`: true, with `capability` declined and why,
//  - for a kernel side above kLargestKernelSide or work above
//    kLaunchWorkBound (OpenclProviderUnsupportedContract), forward and
//    backward alike;
//  - for a Conv2dBackward whose weights are above kBackwardCeilingWeights
//    (OpenclProviderAboveRetentionCeiling): its forward stays taken.
// False, `capability` untouched, when the provider takes it. `r` has passed
// conv2d_contract::ContractError.
inline bool Declines(const NeuralOpRequest& r, NeuralCapability& capability) {
    const auto decline = [&](BackendFallbackReason reason, std::string detail) {
        capability.supported = false;
        capability.reason = reason;
        capability.detail = std::move(detail);
        return true;
    };
    using opencl_mlp_ceiling::Grouped;
    if (r.conv_kernel > kLargestKernelSide) {
        return decline(BackendFallbackReason::OpenclProviderUnsupportedContract,
                       "conv2d kernel side " + std::to_string(r.conv_kernel) + " is above " +
                           std::to_string(kLargestKernelSide) +
                           ", the largest the provider's kernels hold in local memory; it runs on ArrayFire");
    }
    const size_t work = LaunchWork(r);
    if (work > kLaunchWorkBound) {
        return decline(BackendFallbackReason::OpenclProviderUnsupportedContract,
                       "this conv2d call is " + Grouped(work) + " multiply-adds a launch; above " +
                           Grouped(kLaunchWorkBound) +
                           " one launch could pass the time a GPU may take, so it runs on ArrayFire");
    }
    const size_t weights = r.conv_kernel * r.conv_kernel * r.input * r.hidden;
    if (r.op == NeuralOp::Conv2dBackward && weights > kBackwardCeilingWeights) {
        return decline(BackendFallbackReason::OpenclProviderAboveRetentionCeiling,
                       "this conv2d backward has " + Grouped(weights) +
                           " weights (kernel side x kernel side x input channels x output channels); above " +
                           Grouped(kBackwardCeilingWeights) +
                           " the provider's backward is slower than ArrayFire's (measured 0.7x to 0.9x on a GTX "
                           "1050 Ti), so it stays on ArrayFire; the forward stays on the provider");
    }
    return false;
}

}  // namespace cyxwiz::opencl_conv2d_limits
