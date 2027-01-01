#pragma once

// The device-resident attention contract shared by every provider tenant
// (the NVIDIA, OpenCL and oneAPI modules): what a request must be for the
// attention kernels to take it. One copy, so the three providers cannot
// drift apart. The layouts are documented on NeuralOpRequest
// (neural_provider.h).

#include "cyxwiz/neural_provider.h"

#include <cstddef>
#include <limits>
#include <string>

namespace cyxwiz::attention_contract {

// Why the attention kernels do not take `r`; empty when they do.
inline std::string Error(const NeuralOpRequest& r) {
    if (r.dtype != DataType::Float32) return "attention contract is Float32 only";
    if (r.batch == 0 || r.heads == 0 || r.kv_heads == 0 || r.seq == 0 || r.kv_seq == 0) {
        return "attention dimensions must be positive";
    }
    if (r.heads % r.kv_heads != 0) return "heads must be a multiple of kv_heads";
    if (r.head_dim == 0 || r.head_dim > 128) return "attention head_dim must be 1..128";
    if (r.position_strategy != NeuralPositionStrategy::None &&
        r.position_strategy != NeuralPositionStrategy::Alibi) {
        return "attention kernels take positions as none or alibi (RoPE is applied before the call)";
    }
    if (!(r.softmax_scale > 0.0f) || !(r.logit_softcap >= 0.0f)) return "attention scale must be positive";
    if (!(r.attention_dropout >= 0.0f) || !(r.attention_dropout < 1.0f)) {
        return "attention dropout must be in [0, 1)";
    }
    // The kernels index with int
    const size_t limit = static_cast<size_t>(std::numeric_limits<int>::max());
    if (r.batch > limit || r.heads > limit || r.seq > limit || r.kv_seq > limit || r.query_offset > limit ||
        r.sliding_window > limit) {
        return "attention sizes exceed the int range";
    }
    // Fused providers receive each row's Int32 key count packed as a
    // Float32 tensor. Beyond the consecutive integer range a rounded count
    // can expose a padded key or hide a real key. ArrayFire masks in Int32.
    if (r.key_lengths && r.kv_seq > (size_t{1} << std::numeric_limits<float>::digits)) {
        return "attention key lengths exceed exact Float32 integer precision";
    }
    return {};
}

}  // namespace cyxwiz::attention_contract
