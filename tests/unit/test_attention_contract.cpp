#include <catch2/catch_test_macros.hpp>

// The attention contract every provider module applies (one header in the
// providers' folder, not a public one).
#include "../../cyxwiz-backend/src/algorithms/providers/neural_attention_contract.h"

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
