// The time and memory of training steps of a large Dense stack, on the test
// device (CYXWIZ_TEST_ARRAYFIRE_BACKEND): forward, mean squared error, backward
// and the trainer's Adam step (ApplyOptimizerStep), or with "whole" the step
// that stores every new weight at its end, which the trainer took before. Not a
// test: it asserts nothing.
//   bench_large_dense_step <width> <layers> <batch> <steps> [whole]
#include "../src/core/executable_model.h"
#include "../src/core/optimizer_step.h"

#include <cyxwiz/optimizer.h>
#include <cyxwiz/sequential.h>
#include <cyxwiz/tensor.h>

#include <arrayfire.h>
#ifdef _WIN32
#include <windows.h>
#include <psapi.h>
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <thread>
#include <vector>

using namespace cyxwiz;

namespace {

double ProcessMiB() {
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS_EX c{};
    c.cb = sizeof c;
    GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&c), sizeof c);
    return static_cast<double>(c.PrivateUsage) / 1048576.0;
#else
    return 0.0;
#endif
}

double HeldMiB() {  // ArrayFire's, freed buffers it keeps included
    size_t bytes = 0, buffers = 0, locked = 0, locked_buffers = 0;
    af::deviceMemInfo(&bytes, &buffers, &locked, &locked_buffers);
    return static_cast<double>(bytes) / 1048576.0;
}

Tensor Values(const std::vector<size_t>& shape) {
    af::array a = af::randn(static_cast<dim_t>(shape[0]), static_cast<dim_t>(shape[1])) * 0.01f;
    a.eval();
    return Tensor::FromSemanticArray(a, shape);
}

}  // namespace

int main(int argc, char** argv) try {
    if (argc < 5) {
        std::printf("bench_large_dense_step <width> <layers> <batch> <steps> [whole]\n");
        return 2;
    }
    af::info();
    const size_t width = std::strtoull(argv[1], nullptr, 10), layers = std::strtoull(argv[2], nullptr, 10),
                 batch = std::strtoull(argv[3], nullptr, 10);
    const int steps = std::atoi(argv[4]);
    const bool whole = argc > 5 && std::string(argv[5]) == "whole";

    auto sequential = std::make_unique<SequentialModel>();
    for (size_t i = 0; i < layers; ++i) sequential->Add<LinearModule>(width, width);
    for (size_t i = 0; i < layers; ++i)
        sequential->SetParameters({{"layer" + std::to_string(i) + ".weight", Values({width, width})}});
    SequentialExecutableModel model(std::move(sequential));
    AdamOptimizer optimizer(1e-4);
    AdamRoute route;
    OptimizerStepSettings settings;
    settings.joint_adam = &route;
    const Tensor x = Values({batch, width}) * 100.0f, y = Values({batch, width});
    const double weights = static_cast<double>(layers * (width * width + width)) * 4.0 / 1048576.0;
    std::printf("%zu layers of %zu x %zu, %.0f MiB of weights, batch %zu, %s\n", layers, width, width, weights, batch,
                whole ? "every weight stored at the end" : "layer by layer");
    std::fflush(stdout);

    std::atomic<bool> stop{false};
    std::atomic<double> process_peak{0.0};
    std::thread sampler([&] {
        while (!stop) {
            process_peak = (std::max)(process_peak.load(), ProcessMiB());
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
    });
    using Clock = std::chrono::steady_clock;
    const auto ms = [](Clock::time_point a, Clock::time_point b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };
    int result = 0;
    try {
        for (int step = 0; step < steps; ++step) {
            const auto start = Clock::now();
            const Tensor error = model.Forward(x) - y;
            model.Backward(error * (2.0f / static_cast<float>(batch * width)));
            af::sync();
            const auto update = Clock::now();
            auto gradients = model.GetGradients();
            if (whole) {
                auto params = model.GetTrainableParameters();
                optimizer.Step(params, gradients);
                model.SetParameters(params);
            } else {
                ApplyOptimizerStep(model, optimizer, gradients, settings);
            }
            af::sync();
            const auto end = Clock::now();
            const af::array e = error.GetSemanticArray();
            std::printf("step %d: loss %.6f, forward and backward %.0f ms, update %.0f ms, ArrayFire holds %.0f MiB, "
                        "the program's peak %.0f MiB\n",
                        step + 1, af::mean<float>(e * e), ms(start, update), ms(update, end), HeldMiB(),
                        process_peak.load());
            std::fflush(stdout);
        }
    } catch (const std::exception& e) {
        std::printf("stopped: %s\n", e.what());
        result = 1;
    }
    stop = true;
    sampler.join();
    return result;
} catch (const std::exception& e) {
    std::printf("stopped: %s\n", e.what());
    return 1;
}
