#pragma once

#include <cyxwiz/sequential.h>
#include <cyxwiz/neural_provider.h>
#include <cyxwiz/neural_provider_dispatch.h>
#include <arrayfire.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

namespace cyxwiz::test {

// Opt-in, after exact backend activation. ArrayFire's allocated bytes include
// its reusable pool. Locked bytes are live buffers at the sampled boundaries,
// not process RSS, provider-private memory or a kernel's transient peak.
inline void BenchmarkCyxLoop(int repeat) {
    using Clock = std::chrono::steady_clock;
    // Report actual dispatches. An active GPU alone does not establish
    // that the selected shape used a fused attention kernel.
    static thread_local size_t forwards, backwards;
    forwards = backwards = 0;
    const ScopedNeuralDispatchObserver observer([](const NeuralDispatchEvent& event) {
        if (event.outcome != NeuralDispatchOutcome::Ran) return;
        if (event.op == NeuralOpName(NeuralOp::AttentionForward)) ++forwards;
        if (event.op == NeuralOpName(NeuralOp::AttentionBackward)) ++backwards;
    });
    const ScopedNeuralProviderFailurePolicy strict(NeuralProviderFailurePolicy::Fail);
    constexpr int width = 128, heads = 4, steps = 64, batch = 2, decode = 8;
    const auto tensor = [](int b, int t) {
        const auto a = af::randu(af::dim4(b, t, width), f32);
        a.eval();
        return Tensor::FromSemanticArray(a, {size_t(b), size_t(t), size_t(width)});
    };
    const auto sample = [repeat](const char* stage) {
        af::sync();
        size_t pool, buffers, live, locked;
        af::deviceMemInfo(&pool, &buffers, &live, &locked);
        std::printf("MEM %d %s %zu %zu %zu\n", repeat, stage, live, pool, locked);
    };
    const auto measure = [repeat](const char* phase, int tokens, auto run) {
        std::vector<double> times;
        run();
        af::sync();
        for (int i = 0; i < 5; ++i) {
            const auto start = Clock::now();
            run();
            af::sync();
            times.push_back(std::chrono::duration<double>(Clock::now() - start).count());
        }
        std::sort(times.begin(), times.end());
        std::printf("RATE %d %s %.5f %.5f %.5f\n", repeat, phase,
                    tokens / times[2], tokens / times[4], tokens / times[0]);
    };
    TransformerBlockOptions options;
    options.repeat = repeat ? repeat : 1;
    options.num_kv_heads = 1;
    options.sliding_window = 32;
    options.position_encoding = TransformerPositionEncoding::Rope;
    if (repeat > 1) options.step_signal = TransformerStepSignal::InputInjection;
    const auto x = tensor(batch, steps);
    const auto dy = tensor(batch, steps);
    const auto token = tensor(batch, 1);
    af::deviceGC();
    sample("base");
    if (repeat == 0) {
        // The standard encoder uses full, noncausal multi-head attention.
        {
            const auto start = Clock::now();
            TransformerEncoderModule encoder(width, heads, 512, 0, true);
            af::sync();
            std::printf("INIT 0 %.4f\n",
                        std::chrono::duration<double, std::milli>(Clock::now() - start).count());
            sample("init");
            encoder.SetTraining(true);
            encoder.Forward(x);
            sample("forward");
            encoder.Backward(dy);
            sample("backward");
            measure("train", batch * steps, [&] {
                encoder.Forward(x);
                encoder.Backward(dy);
            });
            sample("trained");
            encoder.SetTraining(false);
            measure("inference", batch * steps, [&] { encoder.Forward(x); });
            sample("inference");
        }
        sample("end");
        std::printf("FUSED %d %zu %zu\n", repeat, forwards, backwards);
        return;
    }
    {
        const auto start = Clock::now();
        TransformerDecoderModule block(width, heads, 512, 0, true, 0, options);
        af::sync();
        std::printf("INIT %d %.4f\n", repeat,
                    std::chrono::duration<double, std::milli>(Clock::now() - start).count());
        sample("init");
        block.SetTraining(true);
        block.Forward(x);
        sample("forward");
        block.Backward(dy);
        sample("backward");
        measure("train", batch * steps, [&] {
            block.Forward(x);
            block.Backward(dy);
        });
        sample("trained");
    }
    sample("released");
    {
        TransformerDecoderModule block(width, heads, 512, 0, true, 0, options);
        block.SetTraining(false);
        measure("prefill", batch * steps, [&] {
            block.ResetIncrementalState();
            block.ForwardIncremental(x, 0);
        });
        sample("prefill");
        size_t offset = steps;
        measure("decode", batch * decode, [&] {
            for (int i = 0; i < decode; ++i) block.ForwardIncremental(token, offset++);
        });
        sample("decode");
    }
    sample("end");
    std::printf("FUSED %d %zu %zu\n", repeat, forwards, backwards);
}

} // namespace cyxwiz::test
