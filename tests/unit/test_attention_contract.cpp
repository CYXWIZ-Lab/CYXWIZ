#include <catch2/catch_test_macros.hpp>

// The attention contract every provider module applies (one header in the
// providers' folder, not a public one), and the oneAPI provider's floor.
#include "../../cyxwiz-backend/src/algorithms/providers/neural_attention_contract.h"
#include "../../cyxwiz-backend/src/algorithms/providers/neural_provider_modules.h"
#include "../../cyxwiz-backend/src/algorithms/providers/oneapi_attention_floor.h"

#include <cyxwiz/gpu_execution_modes.h>
#include <cyxwiz/neural_provider_dispatch.h>

#include <cstddef>
#include <limits>
#include <string>

namespace {

cyxwiz::NeuralOpRequest ReferenceAttention() {
    cyxwiz::NeuralOpRequest r;
    r.op = cyxwiz::NeuralOp::AttentionForward;
    r.dtype = cyxwiz::DataType::Float32;
    r.batch = 8;
    r.seq = 256;
    r.kv_seq = 256;
    r.heads = 8;
    r.kv_heads = 8;
    r.head_dim = 64;
    r.softmax_scale = 0.125f;
    return r;
}

}  // namespace

TEST_CASE("The attention contract is one rule for every provider module",
          "[neural_provider][attention][contract]") {
    using cyxwiz::attention_contract::Error;

    SECTION("the reference request, with ALiBi and grouped heads, is taken") {
        auto r = ReferenceAttention();
        CHECK(Error(r).empty());
        r.position_strategy = cyxwiz::NeuralPositionStrategy::Alibi;
        r.kv_heads = 2;
        r.causal = true;
        r.sliding_window = 128;
        r.query_offset = 512;
        r.logit_softcap = 30.0f;
        r.attention_dropout = 0.1f;
        CHECK(Error(r).empty());
    }

    SECTION("each rule refuses with its own reason") {
        auto r = ReferenceAttention();
        r.dtype = cyxwiz::DataType::Float64;
        CHECK(Error(r) == "attention contract is Float32 only");

        r = ReferenceAttention();
        r.kv_seq = 0;
        CHECK(Error(r) == "attention dimensions must be positive");

        r = ReferenceAttention();
        r.kv_heads = 3;
        CHECK(Error(r) == "heads must be a multiple of kv_heads");

        r = ReferenceAttention();
        r.head_dim = 129;
        CHECK(Error(r) == "attention head_dim must be 1..128");
        r.head_dim = 0;
        CHECK(Error(r) == "attention head_dim must be 1..128");

        r = ReferenceAttention();
        r.position_strategy = cyxwiz::NeuralPositionStrategy::Rope;
        CHECK(Error(r) == "attention kernels take positions as none or alibi (RoPE is applied before the call)");

        r = ReferenceAttention();
        r.softmax_scale = 0.0f;
        CHECK(Error(r) == "attention scale must be positive");
        r = ReferenceAttention();
        r.logit_softcap = -1.0f;
        CHECK(Error(r) == "attention scale must be positive");

        r = ReferenceAttention();
        r.attention_dropout = 1.0f;
        CHECK(Error(r) == "attention dropout must be in [0, 1)");
    }

    SECTION("a size the kernels cannot index is refused, for every dimension") {
        const size_t too_large = static_cast<size_t>(std::numeric_limits<int>::max()) + 1;
        const auto with = [&](size_t cyxwiz::NeuralOpRequest::*field) {
            auto r = ReferenceAttention();
            r.*field = too_large;
            // heads must stay a multiple of kv_heads to reach the size rule
            if (field == &cyxwiz::NeuralOpRequest::heads) r.kv_heads = 1;
            return Error(r);
        };
        const std::string refused = "attention sizes exceed the int range";
        CHECK(with(&cyxwiz::NeuralOpRequest::batch) == refused);
        CHECK(with(&cyxwiz::NeuralOpRequest::heads) == refused);
        CHECK(with(&cyxwiz::NeuralOpRequest::seq) == refused);
        CHECK(with(&cyxwiz::NeuralOpRequest::kv_seq) == refused);
        CHECK(with(&cyxwiz::NeuralOpRequest::query_offset) == refused);
        CHECK(with(&cyxwiz::NeuralOpRequest::sliding_window) == refused);
    }
}

// The oneAPI provider's floor, as its QueryCapability applies it after the
// contract. No oneAPI device is needed: the rule is a function of the request.
TEST_CASE("The oneAPI provider leaves attention under its floor on ArrayFire",
          "[neural_provider][attention][contract]") {
    using cyxwiz::oneapi_attention_floor::Declines;
    const size_t floor = cyxwiz::provider_modules::kOneapiAttentionFloorScoresDefault;
    CHECK(floor == 1024u * 1024u);
#ifdef CYXWIZ_HAS_ONEAPI_DNN_PROVIDER
    CHECK(cyxwiz::OneapiProviderAttentionFloorScores() == floor);
#endif

    SECTION("under the floor: declined, with its own reason, the sizes and the measurements") {
        auto r = ReferenceAttention();  // 256 x 256 tokens
        REQUIRE(cyxwiz::attention_contract::Error(r).empty());
        cyxwiz::NeuralCapability capability;
        capability.supported = true;
        REQUIRE(Declines(r, floor, capability));
        CHECK_FALSE(capability.supported);
        CHECK(capability.reason == cyxwiz::BackendFallbackReason::OneapiProviderBelowRetentionFloor);
        CHECK(std::string(cyxwiz::BackendFallbackReasonName(capability.reason)) ==
              "oneapi_provider_below_retention_floor");
        INFO(capability.detail);
        CHECK(capability.detail.find("256 x 256 tokens is 65536 attention scores") != std::string::npos);
        CHECK(capability.detail.find("floor of 1048576") != std::string::npos);
        CHECK(capability.detail.find("0.45x of ArrayFire at 256 tokens") != std::string::npos);

        // One short side is enough: a kv-cache step (1 query token) and 1,023 x 1,024
        r.seq = 1;
        r.kv_seq = 101;
        CHECK(Declines(r, floor, capability));
        r.seq = 1023;
        r.kv_seq = 1024;
        CHECK(Declines(r, floor, capability));
    }

    SECTION("at the floor and above: taken, the capability untouched") {
        auto r = ReferenceAttention();
        r.seq = 1024;
        r.kv_seq = 1024;
        cyxwiz::NeuralCapability capability;
        capability.reason = cyxwiz::BackendFallbackReason::BackendInternalError;
        CHECK_FALSE(Declines(r, floor, capability));
        CHECK(capability.reason == cyxwiz::BackendFallbackReason::BackendInternalError);
        CHECK(capability.detail.empty());
        r.seq = 512;
        r.kv_seq = 2048;  // the product counts, not either side
        CHECK_FALSE(Declines(r, floor, capability));
        r.seq = 2048;
        r.kv_seq = 2048;
        CHECK_FALSE(Declines(r, floor, capability));
    }

    SECTION("a floor of 0 (the tests' override) declines nothing") {
        auto r = ReferenceAttention();
        r.seq = 1;
        r.kv_seq = 1;
        cyxwiz::NeuralCapability capability;
        CHECK_FALSE(Declines(r, 0, capability));
    }

    SECTION("the registry of record asks the oneAPI provider at its floor, the other providers at 256 tokens") {
        using cyxwiz::DeviceType;
        using cyxwiz::GpuOperationFamily;
        const cyxwiz::DeclaredComputePath* oneapi =
            cyxwiz::FindDeclaredComputePath(GpuOperationFamily::FusedAttention, DeviceType::ONEAPI);
        REQUIRE(oneapi != nullptr);
        const auto requests = cyxwiz::ReferenceProviderRequests(*oneapi, {DeviceType::ONEAPI, 0});
        REQUIRE(requests.size() == 2);
        for (const auto& request : requests) {
            INFO(cyxwiz::NeuralOpName(request.op));
            CHECK(request.seq == 1024);
            CHECK(cyxwiz::attention_contract::Error(request).empty());
            cyxwiz::NeuralCapability capability;
            CHECK_FALSE(Declines(request, floor, capability));
        }
        for (const DeviceType device : {DeviceType::CUDA, DeviceType::OPENCL}) {
            const cyxwiz::DeclaredComputePath* other =
                cyxwiz::FindDeclaredComputePath(GpuOperationFamily::FusedAttention, device);
            REQUIRE(other != nullptr);
            const auto shared = cyxwiz::ReferenceProviderRequests(*other, {device, 0});
            REQUIRE_FALSE(shared.empty());
            CHECK(shared.front().seq == 256);
        }
    }
}
