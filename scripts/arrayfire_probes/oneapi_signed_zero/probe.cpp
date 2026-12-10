// Probe: does an ArrayFire backend keep the sign of -0 through sin and sqrt,
// keep NaN through max, min and clamp, and give the same bits when the same
// matrix product and sums run twice? Depends on ArrayFire only. Found
// 2026-12-07 on an Intel Iris Xe (ArrayFire 3.10.0): the CyxWiz contract test
// saw sin(-0) = +0 and clip(NaN) = the bound, and PPO training with equal
// seeds was not bit-identical on oneAPI.
//
//   oneapi_signed_zero_probe [cpu|cuda|opencl|oneapi]
//
// Prints one line per check and exits 1 if any check differs from IEEE 754
// and PyTorch (sin(-0) = -0, sqrt(-0) = -0, NaN stays NaN) or from itself on
// a rerun.

#define NOMINMAX
#include <arrayfire.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

namespace {

int failures = 0;

void SignedZero(const char* what, const af::array& result) {
    float host[2] = {1.0f, 1.0f};
    result.host(host);
    const bool kept = host[0] == 0.0f && std::signbit(host[0]) && host[1] == 0.0f && !std::signbit(host[1]);
    std::printf("%-26s %-5s -0 -> %s0, +0 -> %s0\n", what, kept ? "ok" : "WRONG", std::signbit(host[0]) ? "-" : "+",
                std::signbit(host[1]) ? "-" : "+");
    if (!kept) ++failures;
}

// IEEE 754 and PyTorch: NaN in, NaN out (torch.clamp, torch.maximum and torch.minimum keep NaN).
void KeepsNaN(const char* what, const af::array& result) {
    float host = 0.0f;
    result.host(&host);
    const bool kept = std::isnan(host);
    std::printf("%-26s %-5s NaN -> %g\n", what, kept ? "ok" : "WRONG", host);
    if (!kept) ++failures;
}

// The same operation `runs` times on the same inputs: every result's bits equal the first's.
template <typename Op>
void SameBits(const char* what, Op op, int runs) {
    const af::array first = op();
    std::vector<float> want(static_cast<size_t>(first.elements()));
    first.host(want.data());
    int differing = 0;
    float largest = 0.0f;
    for (int r = 1; r < runs; ++r) {
        std::vector<float> got(want.size());
        op().host(got.data());
        bool same = true;
        for (size_t i = 0; i < got.size(); ++i) {
            if (std::memcmp(&got[i], &want[i], sizeof(float)) != 0) {
                same = false;
                largest = std::fmax(largest, std::fabs(got[i] - want[i]));
            }
        }
        differing += same ? 0 : 1;
    }
    std::printf("%-26s %-5s %d of %d reruns differ (largest difference %g)\n", what, differing ? "WRONG" : "ok",
                differing, runs - 1, largest);
    if (differing) ++failures;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc > 1) {
            const char* name = argv[1];
            if (!std::strcmp(name, "cpu")) af::setBackend(AF_BACKEND_CPU);
            else if (!std::strcmp(name, "cuda")) af::setBackend(AF_BACKEND_CUDA);
            else if (!std::strcmp(name, "opencl")) af::setBackend(AF_BACKEND_OPENCL);
            else if (!std::strcmp(name, "oneapi")) af::setBackend(AF_BACKEND_ONEAPI);
            else {
                std::fprintf(stderr, "usage: %s [cpu|cuda|opencl|oneapi]\n", argv[0]);
                return 2;
            }
        }
        af::info();
        std::printf("\n");
        const float zeros[2] = {-0.0f, 0.0f};
        const af::array x(2, zeros);
        SignedZero("sin", af::sin(x));
        SignedZero("sqrt", af::sqrt(x));
        SignedZero("x * 1", x * 1.0f);
        SignedZero("copy", x.copy());
        // The same zeros among infinities and NaN, as the CyxWiz contract test has them.
        const float inf = std::numeric_limits<float>::infinity(), nan = std::numeric_limits<float>::quiet_NaN();
        const float extremes[7] = {-inf, -1.0f, -0.0f, 0.0f, 1.0f, inf, nan};
        const af::array e(7, extremes);
        SignedZero("sin, among inf and NaN", af::join(0, af::sin(e(2)), af::sin(e(3))));

        const af::array n(1, &nan);
        KeepsNaN("max(NaN, -0.5)", af::max(n, -0.5f));
        KeepsNaN("min(NaN, 0.5)", af::min(n, 0.5f));
        KeepsNaN("min(max(NaN, -0.5), 0.5)", af::min(af::max(n, -0.5f), 0.5f));
        KeepsNaN("clamp(NaN, -0.5, 0.5)", af::clamp(n, -0.5, 0.5));

        af::setSeed(7);
        const af::array a = af::randn(256, 64, f32);
        const af::array b = af::randn(256, 64, f32);
        const af::array v = af::randn(65536, f32);
        const int runs = 20;
        SameBits("matmul(a^T, b) [64x64]", [&] { return af::matmul(a, b, AF_MAT_TRANS, AF_MAT_NONE); }, runs);
        SameBits("matmul(a, b^T) [256x256]", [&] { return af::matmul(a, b, AF_MAT_NONE, AF_MAT_TRANS); }, runs);
        SameBits("sum of 65536", [&] { return af::sum(v); }, runs);
        SameBits("sum(a, 0) [1x64]", [&] { return af::sum(a, 0); }, runs);
        SameBits("sum(a, 1) [256x1]", [&] { return af::sum(a, 1); }, runs);
    } catch (const af::exception& e) {
        std::fprintf(stderr, "ArrayFire error: %s\n", e.what());
        return 2;
    }
    std::printf("%s\n", failures == 0 ? "all checks ok" : "some checks WRONG");
    return failures == 0 ? 0 : 1;
}
