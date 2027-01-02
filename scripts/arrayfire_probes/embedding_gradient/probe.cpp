#include "../../../cyxwiz-backend/src/algorithms/layers/embedding_gradient.h"

#include <algorithm>
#include <climits>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

af_backend Backend(const std::string& name) {
    if (name == "cpu") return AF_BACKEND_CPU;
    if (name == "cuda") return AF_BACKEND_CUDA;
    if (name == "opencl") return AF_BACKEND_OPENCL;
    if (name == "oneapi") return AF_BACKEND_ONEAPI;
    throw std::invalid_argument("expected cpu, cuda, opencl or oneapi");
}

// Exercise the workaround on all backends, including machines without SYCL.
void CheckOrder(const std::vector<int>& ids, int vocabulary) {
    std::vector<unsigned> expected(ids.size());
    std::iota(expected.begin(), expected.end(), 0u);
    std::stable_sort(expected.begin(), expected.end(),
                     [&](unsigned a, unsigned b) { return ids[a] < ids[b]; });
    af::array keys(ids.size(), ids.data()), order;
    cyxwiz::detail::RadixOrderEmbeddingIds(keys, order, vocabulary);
    std::vector<unsigned> actual(ids.size());
    std::vector<int> sorted(ids.size());
    order.host(actual.data());
    keys.host(sorted.data());
    for (size_t i = 0; i < ids.size(); ++i) {
        if (actual[i] != expected[i] || sorted[i] != ids[expected[i]]) {
            throw std::runtime_error("incorrect stable token order at " + std::to_string(i));
        }
    }
}

void CheckGradient(const std::vector<int>& ids, int vocabulary, int width, int pad) {
    std::vector<float> rows(ids.size() * width), expected(vocabulary * width);
    for (int col = 0; col < width; ++col) {
        for (size_t i = 0; i < ids.size(); ++i) {
            const float value = static_cast<float>((i + 7 * col) % 31) - 15;
            rows[i + col * ids.size()] = value;
            if (ids[i] >= 0 && ids[i] < vocabulary && ids[i] != pad) {
                expected[ids[i] + col * vocabulary] += value;
            } else {
                rows[i + col * ids.size()] = i % 2 ? std::numeric_limits<float>::infinity()
                                                     : std::numeric_limits<float>::quiet_NaN();
            }
        }
    }

    af::array dw = af::constant(0.0f, vocabulary, width);
    cyxwiz::detail::ScatterEmbeddingGradient(
        dw, af::array(ids.size(), ids.data()), af::array(ids.size(), width, rows.data()), pad);
    std::vector<float> actual(expected.size());
    dw.host(actual.data());
    if (actual != expected) {
        throw std::runtime_error("incorrect embedding gradient for " +
                                 std::to_string(ids.size()) + " tokens");
    }
}

}  // namespace

int main(int argc, char** argv) try {
    if (argc < 2 || argc > 3) throw std::invalid_argument("specify backend [device]");
    const auto requested = Backend(argv[1]);
    const int device = argc == 3 ? std::stoi(argv[2]) : 0;
    af::setBackend(requested);
    af::setDevice(device);
    if (af::getActiveBackend() != requested || af::getDevice() != device) {
        throw std::runtime_error("wrong ArrayFire backend or device");
    }
    af::info();
    std::cout << "Checking stable order on " << argv[1] << " device " << device << std::endl;
    CheckOrder({INT_MAX - 1, 1, 0, 1 << 30, 1, INT_MAX - 1, 2}, INT_MAX);
    CheckOrder({7, 7, 7}, 8);
    CheckOrder({0, 0}, 1);
    std::vector<int> batch(1025);
    for (size_t i = 0; i < batch.size(); ++i) batch[i] = static_cast<int>(i * 17 % 257);
    CheckOrder(batch, 257);
    std::cout << "Checking gradient sums" << std::endl;
    CheckGradient({0, 0, -1, 5}, 5, 2, 0);
    CheckGradient({0, 3, 0}, 5, 2, 0);
    CheckGradient({3, 3, 3}, 4, 1, -1);
    CheckGradient({16, 1, 0, 9, 1, 16, 0, 16, 9, 17, -1}, 17, 3, 0);
    CheckGradient(batch, 257, 8, -1);
    CheckGradient({0, 1, 0, -1, 4}, 4, 3, 1);
    CheckGradient({0}, 1, 1, -1);
    CheckGradient({1}, 2, 2, 1);
    batch.resize(4097, 0);
    CheckGradient(batch, 257, 8, 0);
    CheckGradient(std::vector<int>(4097, 0), 2, 2, 0);
    std::cout << "Embedding gradient checks passed" << std::endl;
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << std::endl;
    return 1;
}
