#pragma once

// The oneAPI provider's attention floor set for one scope, then put back: the
// parity tests and the benchmark ask the provider at sizes under its floor
// (1,024 x 1,024 scores), where it would otherwise decline. Only in a build
// with the oneAPI provider.

#ifdef CYXWIZ_HAS_ONEAPI_DNN_PROVIDER
#include <cyxwiz/neural_provider.h>

#include <cstddef>

class OneapiAttentionFloorOverride {
public:
    explicit OneapiAttentionFloorOverride(size_t floor_scores) {
        cyxwiz::SetOneapiProviderAttentionFloorForTesting(floor_scores);
    }
    ~OneapiAttentionFloorOverride() { cyxwiz::SetOneapiProviderAttentionFloorForTesting(previous_); }
    OneapiAttentionFloorOverride(const OneapiAttentionFloorOverride&) = delete;
    OneapiAttentionFloorOverride& operator=(const OneapiAttentionFloorOverride&) = delete;

private:
    size_t previous_ = cyxwiz::OneapiProviderAttentionFloorScores();
};
#endif
