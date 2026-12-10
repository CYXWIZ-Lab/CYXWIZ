#pragma once

// The device-resident contract of the joint Adam step (NeuralOp::AdamStep:
// every tensor of an update in a few launches, with the global-norm clip),
// shared by every provider tenant that serves it (the NVIDIA and OpenCL
// modules): what a request must be for their kernels to take it, and the
// buffers a call must bring. One copy, so the providers cannot drift apart.
// The layout is documented on NeuralOpRequest (neural_provider.h).

#include "cyxwiz/neural_provider.h"

#include <cstddef>
#include <string>

namespace cyxwiz::adam_contract {

// Why the Adam kernels do not take `r`; empty when they do.
inline std::string Error(const NeuralOpRequest& r) {
    if (r.op != NeuralOp::AdamStep) return std::string(NeuralOpName(r.op)) + " is not the joint Adam step";
    if (!r.device_resident) return "adam_step runs device-resident only";
    if (r.dtype != DataType::Float32) return "adam_step is Float32 only";
    if (r.adam_tensors < 1 || r.adam_tensors > NeuralOpRequest::kMaxAdamTensors) return "adam_step takes 1 to 32 tensors";
    if (!(r.adam_bias_correction1 > 0.0f) || !(r.adam_bias_correction2 > 0.0f))
        return "adam_step needs positive bias corrections";
    return {};
}

// Why `buffers` do not fit `r`, a request Error takes; empty when they do.
// Each tensor t brings param, grad, m, v (inputs 4t to 4t + 3) and receives
// param', m', v' (outputs 3t to 3t + 2), all seven of one size, not empty.
inline std::string BufferError(const NeuralOpRequest& r, const NeuralDeviceOpBuffers& buffers) {
    const size_t tensors = r.adam_tensors;
    const auto& in = buffers.inputs;
    const auto& out = buffers.outputs;
    if (in.size() != 4 * tensors || out.size() != 3 * tensors)
        return "adam_step buffers do not match the request (param, grad, m, v -> param', m', v' per tensor)";
    for (size_t t = 0; t < tensors; ++t) {
        const size_t n = in[4 * t].elements;
        if (n == 0 || in[4 * t + 1].elements != n || in[4 * t + 2].elements != n || in[4 * t + 3].elements != n ||
            out[3 * t].elements != n || out[3 * t + 1].elements != n || out[3 * t + 2].elements != n)
            return "adam_step: a tensor's param, grad, m, v and outputs differ in size";
    }
    return {};
}

}  // namespace cyxwiz::adam_contract
