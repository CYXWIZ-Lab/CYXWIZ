#pragma once

// The oneAPI provider's attention floor: attention whose score matrix
// (query tokens x key tokens) is smaller than the floor stays on ArrayFire,
// where the host-staged provider measured slower. A rule of its own, beside
// the attention contract (neural_attention_contract.h), so it is tested
// without a oneAPI device: the provider registers only beside ArrayFire's
// oneAPI backend. The floor's value is the provider's
// (OneapiProviderAttentionFloorScores).

#include "cyxwiz/neural_provider.h"

#include <cstddef>
#include <string>

namespace cyxwiz::oneapi_attention_floor {

// Whether the provider declines `r` for its size: true, with `capability`
// declined for OneapiProviderBelowRetentionFloor and the sizes and the
// measurements in its detail, when seq x kv_seq is under `floor_scores`;
// false, `capability` untouched, at or above it (a floor of 0 declines
// nothing). `r` has passed the attention contract (each size fits an int).
inline bool Declines(const NeuralOpRequest& r, size_t floor_scores, NeuralCapability& capability) {
    const size_t scores = r.seq * r.kv_seq;
    if (scores >= floor_scores) return false;
    capability.supported = false;
    capability.reason = BackendFallbackReason::OneapiProviderBelowRetentionFloor;
    capability.detail = std::to_string(r.seq) + " x " + std::to_string(r.kv_seq) + " tokens is " +
                        std::to_string(scores) + " attention scores, below the oneAPI provider's floor of " +
                        std::to_string(floor_scores) +
                        ": the host-staged provider measured 0.45x of ArrayFire at 256 tokens, 0.57x at 512, 1.3x "
                        "at 1,024 and 3.1x at 2,048 on an integrated GPU, so shorter attention stays on ArrayFire";
    return true;
}

}  // namespace cyxwiz::oneapi_attention_floor
