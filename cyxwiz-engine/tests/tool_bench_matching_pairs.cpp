// Matching pairs benchmark: Paired Embeddings and Matching Pairs Loss.
//
// How long does the end of two encoders take, and how much memory, as the batch
// grows? Every row is scored against every other, so both grow with the square
// of the batch. For each batch size, form and number of numbers that say which
// rows are the same item (1: an item number; 200: a text's tokens) it times one
// training step of the two: the layer's and the loss's forward and backward.
// Beside it the least such a step can do, its three matrix products alone.
//
//   cyxwiz-bench-matching-pairs [--rows N,N,...] [--numbers K] [--steps S]
//
// CYXWIZ_TEST_ARRAYFIRE_BACKEND=cuda|opencl|cpu picks the device. Prints one
// JSON line per measurement: the median milliseconds of a step, and the memory
// ArrayFire took for it beyond its inputs.

#include "computation_truth/test_device_selection.h"

#include <cyxwiz/layers/paired_embeddings.h>
#include <cyxwiz/losses/matching_pairs.h>

#include <arrayfire.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <functional>
#include <random>
#include <sstream>
#include <string>
#include <vector>

using namespace cyxwiz;

namespace {

size_t Held() {
    size_t bytes = 0, buffers = 0, in_use = 0, buffers_in_use = 0;
    af::deviceMemInfo(&bytes, &buffers, &in_use, &buffers_in_use);
    return bytes;
}

struct Measured {
    double milliseconds = 0.0;  // the median step
    double megabytes = 0.0;     // taken by ArrayFire beyond what it held before
};

Measured Measure(int steps, const std::function<void()>& step) {
    af::sync();
    af::deviceGC();
    const size_t before = Held();
    for (int warm = 0; warm < 2; ++warm) step();  // the device's programs are made once
    af::sync();
    std::vector<double> times;
    for (int i = 0; i < steps; ++i) {
        const auto start = std::chrono::steady_clock::now();
        step();
        af::sync();
        times.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
    }
    std::nth_element(times.begin(), times.begin() + times.size() / 2, times.end());
    // ArrayFire keeps the memory it took, so this is about the most it held at once.
    return {times[times.size() / 2], static_cast<double>((std::max)(Held(), before) - before) / (1 << 20)};
}

Tensor Random(size_t rows, size_t numbers, unsigned seed) {
    std::mt19937 random(seed);
    std::normal_distribution<float> normal;
    std::vector<float> values(rows * numbers);
    for (float& value : values) value = normal(random);
    return Tensor({rows, numbers}, values.data(), DataType::Float32);
}

// One row in eight is the same item as the row before it.
Tensor Items(size_t rows, size_t width) {
    std::mt19937 random(5);
    std::vector<int32_t> ids(rows * width);
    for (size_t row = 0; row < rows; ++row)
        for (size_t i = 0; i < width; ++i)
            ids[row * width + i] = row % 8 == 7 ? ids[(row - 1) * width + i] : static_cast<int32_t>(random() % 30000);
    return width == 1 ? Tensor({rows}, ids.data(), DataType::Int32) : Tensor({rows, width}, ids.data(), DataType::Int32);
}

void Run(size_t rows, size_t numbers, int steps) {
    const Tensor a = Random(rows, numbers, 1), b = Random(rows, numbers, 2);
    const af::array p = a.GetSemanticArray(), q = b.GetSemanticArray();
    af::eval(p);
    af::eval(q);
    const Measured least = Measure(steps, [&] {
        const af::array scores = af::matmulNT(p, q);
        af::array to_p = af::matmul(scores, q), to_q = af::matmulTN(scores, p);
        to_p.eval();
        to_q.eval();
    });
    std::printf("{\"rows\": %zu, \"numbers\": %zu, \"what\": \"three products\", \"ms\": %.3f, \"mb\": %.1f}\n", rows,
                numbers, least.milliseconds, least.megabytes);
    for (const size_t width : {size_t{1}, size_t{200}}) {
        const Tensor items = Items(rows, width);
        items.GetSemanticArray().eval();
        for (const MatchingPairsForm form : {MatchingPairsForm::Softmax, MatchingPairsForm::Sigmoid}) {
            PairedEmbeddings layer(form, 10.0f);
            MatchingPairsLoss loss(form);
            const Measured step = Measure(steps, [&] {
                const Tensor pairs = layer.ForwardInputs({a, b});
                loss.Forward(pairs, items);
                const std::vector<Tensor> gradients = layer.BackwardInputs(loss.Backward(pairs, items));
            });
            std::printf("{\"rows\": %zu, \"numbers\": %zu, \"what\": \"%s\", \"item_numbers\": %zu, \"ms\": %.3f, "
                        "\"mb\": %.1f}\n",
                        rows, numbers, form == MatchingPairsForm::Softmax ? "softmax" : "sigmoid", width,
                        step.milliseconds, step.megabytes);
            std::fflush(stdout);
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    std::vector<size_t> rows{64, 512, 2048};
    size_t numbers = 256;
    int steps = 15;
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string name = argv[i], value = argv[i + 1];
        if (name == "--rows") {
            rows.clear();
            std::istringstream list(value);
            for (std::string one; std::getline(list, one, ',');) rows.push_back(std::stoul(one));
        } else if (name == "--numbers") {
            numbers = std::stoul(value);
        } else if (name == "--steps") {
            steps = (std::max)(1, std::stoi(value));
        } else {
            std::fprintf(stderr, "unknown option %s\n", name.c_str());
            return 2;
        }
    }
    if (!test::SelectTestDeviceFromEnvironment()) return 2;
    try {
        for (const size_t n : rows) Run(n, numbers, steps);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
    return 0;
}
