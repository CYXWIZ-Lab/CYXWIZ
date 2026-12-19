#include <catch2/catch_test_macros.hpp>
#include <cyxwiz/layers/attention.h>
#include <cyxwiz/layers/transformer.h>
#include <cyxwiz/losses/regression.h>
#include <cyxwiz/neural_provider_dispatch.h>
#include <cyxwiz/optimizers/adam.h>
#include <cyxwiz/sequential.h>
#include "algorithms/arrayfire_backend_utils.h"

#include <arrayfire.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>

namespace {
using namespace cyxwiz;

struct ProviderSwitch {
    bool previous = NeuralProvidersDisabledForTesting();
    explicit ProviderSwitch(bool disable) { SetNeuralProvidersDisabledForTesting(disable); }
    ~ProviderSwitch() { SetNeuralProvidersDisabledForTesting(previous); }
};

void IdentityProjections(MultiHeadAttentionLayer& layer) {
    auto one = Tensor::Ones({1, 1});
    layer.SetParameters({{"W_q", one}, {"W_k", one}, {"W_v", one}, {"W_o", one}});
}

TEST_CASE("Explicit masks and key padding can jointly block a query", "[attention][mask]") {
    MultiHeadAttentionLayer layer(1, 1, 0.f, false);
    IdentityProjections(layer);
    const int32_t lengths[] = {1, 2, 0};
    layer.SetSequenceLengths(std::make_shared<SequenceLengths>(Tensor({3}, lengths, DataType::Int32), 2));
    const float neg_inf = -std::numeric_limits<float>::infinity();
    const float offsets[] = {neg_inf, 0, 0, neg_inf};
    const Tensor mask({2, 2}, offsets, DataType::Float32);
    const Tensor x = Tensor::Ones({3, 2, 1});
    const auto y = layer.Forward(x, x, x, &mask);
    const auto dx = layer.Backward(x);
    const float expected[] = {0, 1, 1, 1, 0, 0};
    const float expected_dx[] = {1, 0, 1, 1, 0, 0};
    for (size_t i = 0; i < 6; ++i) {
        CHECK(y.ReadData<float>()[i] == expected[i]);
        CHECK(dx.ReadData<float>()[i] == expected_dx[i]);
    }
}

TEST_CASE("A finite future or expired score cannot overcome causal exclusion", "[attention][mask]") {
    ProviderSwitch portable(true);
    MultiHeadAttentionLayer layer(1, 1, 0.f, false);
    IdentityProjections(layer);
    const float samples[] = {1.f, 2e9f, 1.f};
    const Tensor x({1, 3, 1}, samples, DataType::Float32);
    for (int window : {0, 1}) {
        CAPTURE(window);
        const auto mask = TransformerDecoderLayer::GenerateCausalMask(3, window);
        auto check = [&](const Tensor& y) {
            CHECK(y.ReadData<float>()[0] == 1.f);
            CHECK(y.ReadData<float>()[2] == (window == 1 ? 1.f : 2e9f));
        };
        check(layer.Forward(x, x, x, &mask));
        layer.DeclareStandardMask(true, window);
        check(layer.Forward(x));
        layer.ClearStandardMaskDeclaration();
        layer.BeginIncremental(0, window);
        check(layer.Forward(x));
        layer.EndIncremental();
    }
}

TEST_CASE("A zero-length batch row contributes no attention or gradient", "[attention][mask]") {
    MultiHeadAttentionLayer layer(1, 1, 0.f, false);
    IdentityProjections(layer);
    const int32_t lengths[] = {0, 2};
    layer.SetSequenceLengths(std::make_shared<SequenceLengths>(Tensor({2}, lengths, DataType::Int32), 2));
    const Tensor x = Tensor::Ones({2, 2, 1});
    const auto y = layer.Forward(x);
    const auto dx = layer.Backward(x);
    for (size_t i = 0; i < 4; ++i) {
        CHECK(y.ReadData<float>()[i] == float(i >= 2));
        CHECK(dx.ReadData<float>()[i] == float(i >= 2));
    }
}

TEST_CASE("Cyx Attention matches materialized outputs and gradients across route changes",
          "[.][cyx_attention_parity]") {
    if (af::getActiveBackend() != AF_BACKEND_CUDA) SKIP("Requires an ArrayFire CUDA device");
    ScopedNeuralProviderFailurePolicy strict(NeuralProviderFailurePolicy::Fail);
    SeedCurrentArrayFireRandomEngine(671);
    const auto x = Tensor::FromSemanticArray(af::randu(2, 40, 128) - 0.5f, {2, 40, 128});
    const auto dy = Tensor::FromSemanticArray(af::randu(2, 40, 128) - 0.5f, {2, 40, 128});
    for (bool norm : {false, true}) {
        CAPTURE(norm);
        MultiHeadAttentionLayer layer(128, 4, 0.f, true, 2);
        layer.SetQKNorm(norm);
        layer.SetRotaryEmbedding(true, 10000.f, norm ? 1.f : 0.5f);
        layer.SetTraining(true);
        layer.DeclareStandardMask(true, 13);
        ProviderSwitch fused(false);
        const auto y = layer.Forward(x);
        REQUIRE(layer.LastForwardUsedFusedAttention());
        const auto dx = layer.Backward(dy);
        const auto params = layer.GetParameters();
        auto compare = [](const Tensor& a, const Tensor& b) {
            REQUIRE(a.Shape() == b.Shape());
            const auto delta = af::abs(a.GetSemanticArray() - b.GetSemanticArray());
            CHECK(af::allTrue<bool>(delta <= 2e-4f + 1e-4f * af::abs(b.GetSemanticArray())));
        };
        ProviderSwitch portable(true);
        const auto mask = TransformerDecoderLayer::GenerateCausalMask(40, 13);
        compare(y, layer.Forward(x, x, x, &mask));
        REQUIRE_FALSE(layer.LastForwardUsedFusedAttention());
        compare(dx, layer.Backward(dy));
        const auto reference = layer.GetParameters();
        size_t gradient_count = 0;
        for (const auto& [name, tensor] : params) {
            if (name.find("grad_") != 0) continue;
            CAPTURE(name);
            compare(tensor, reference.at(name));
            ++gradient_count;
        }
        CHECK(gradient_count == (norm ? 10 : 8));
    }
}

struct Events {
    size_t reads = 0, bytes = 0, forwards = 0, backwards = 0, failed = 0;
};
thread_local Events events;

void OnDispatch(const NeuralDispatchEvent& event) {
    if (event.outcome == NeuralDispatchOutcome::Failed) ++events.failed;
    if (event.outcome != NeuralDispatchOutcome::Ran) return;
    if (event.op_code == NeuralOp::AttentionForward) ++events.forwards;
    if (event.op_code == NeuralOp::AttentionBackward) ++events.backwards;
}

void OnRead(const ArrayFireHostSyncEvent& event) {
    ++events.reads;
    events.bytes += event.bytes;
}

// Run directly with [cyx_attention_training]. The timer excludes JIT warmup,
// explicit memory sampling and scalar reporting. A fresh process per route
// avoids carrying the device allocator's high water mark between routes.
TEST_CASE("Cyx Attention learns a seeded sequence mapping", "[.][cyx_attention_training]") {
    if (af::getActiveBackend() != AF_BACKEND_CUDA) SKIP("Requires an ArrayFire CUDA device");
    const bool fused = std::getenv("CYXWIZ_BENCH_FUSED") != nullptr;
    const bool longer = std::getenv("CYXWIZ_BENCH_LONG") != nullptr;
    ProviderSwitch enabled(!fused);
    ScopedNeuralProviderFailurePolicy strict(NeuralProviderFailurePolicy::Fail);
    SeedCurrentArrayFireRandomEngine(671);
    const size_t batch = longer ? 4 : 32, seq = longer ? 256 : 8;
    constexpr size_t width = 256, heads = 8;
    MultiHeadAttentionOptions config;
    config.rope = config.causal = config.qk_norm = true;
    MultiHeadAttentionModule layer(width, heads, 0.f, true, config);
    layer.SetTraining(true);
    MSELoss mse;
    AdamOptimizer adam(0.0003);
    Tensor inputs[2], targets[2];
    for (int i = 0; i < 2; ++i) {
        auto x = af::randu(batch, seq, width) - 0.5f;
        auto y = af::tanh(0.35f * x);
        x.eval();
        y.eval();
        inputs[i] = Tensor::FromSemanticArray(x, {batch, seq, width});
        targets[i] = Tensor::FromSemanticArray(y, {batch, seq, width});
    }
    auto step = [&](int i) {
        auto out = layer.Forward(inputs[i]);
        auto loss = mse.Forward(out, targets[i]);
        loss.GetSemanticArray().eval();
        layer.Backward(mse.Backward(out, targets[i]));
        auto params = layer.GetParameters();
        auto grads = layer.GetGradients();
        std::string reason;
        if (!AdamOptimizer::StepTogether({{&adam, &params, &grads}}, 0, reason)) {
            if (fused) throw std::runtime_error("Joint Adam did not run: " + reason);
            adam.Step(params, grads);
        }
        layer.SetParameters(params);
        return loss;
    };
    constexpr int warm = 8, repeats = 7, steps = 12;
    const float first = step(0).ReadData<float>()[0];
    for (int i = 1; i < warm; ++i) step(i % 2);
    af::sync();
    // The same probe on both builds. Locked bytes are live ArrayFire-managed
    // device buffers; the allocation pool also includes reusable blocks.
    auto memory = [&](const char* where) {
        size_t allocated, allocations, locked, locks;
        af::sync();
        af::deviceMemInfo(&allocated, &allocations, &locked, &locks);
        std::printf("MEM %s locked=%zu allocated=%zu\n", where, locked, allocated);
    };
    memory("step");
    {
        auto out = layer.Forward(inputs[0]);
        memory("forward");
    }
    std::vector<double> times;
    events = {};
    {
        ScopedNeuralDispatchObserver dispatch(OnDispatch);
        ScopedArrayFireHostSyncObserver reads(OnRead);
        for (int repeat = 0; repeat < repeats; ++repeat) {
            af::sync();
            const auto start = std::chrono::steady_clock::now();
            for (int i = 0; i < steps; ++i) step(i % 2);
            af::sync();
            times.push_back(std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - start).count() / steps);
        }
    }
    memory("end");
    const auto loss = mse.Forward(layer.Forward(inputs[0]), targets[0]);
    const float last = loss.ReadData<float>()[0];
    for (auto ms : times) std::printf("STEP_MS %.6f\n", ms);
    std::sort(times.begin(), times.end());
    std::printf("RESULT fused=%d batch=%zu seq=%zu ms=%.6f loss=%.9g->%.9g steps=%d "
                "forwards=%zu backwards=%zu failed=%zu sync=%zu bytes=%zu\n",
                int(fused), batch, seq, times[repeats / 2], first, last, adam.GetStepCount(),
                events.forwards, events.backwards, events.failed, events.reads, events.bytes);
    CHECK(af::getActiveBackend() == AF_BACKEND_CUDA);
    CHECK(std::isfinite(first));
    CHECK(std::isfinite(last));
    CHECK(last < first);
    CHECK(adam.GetStepCount() == warm + steps * repeats);
    CHECK(events.forwards == (fused ? repeats * steps : 0));
    CHECK(events.backwards == events.forwards);
    CHECK(events.failed == 0);
    CHECK(events.reads == 0);
}
}  // namespace
