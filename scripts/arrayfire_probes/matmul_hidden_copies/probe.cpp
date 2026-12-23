// Do matrix products that are not waited for hold memory ArrayFire does not count?
// One product a layer, as a Dense stack's forward and backward make them; the
// program's memory is sampled every 5 ms: waiting after each, not waiting, and as
// the Engine multiplies (DeviceMatMul). See README.md. Windows only.
//   matmul_hidden_copies_probe [device] [width] [layers]
#include "arrayfire_matmul.h"
#include <arrayfire.h>
#include <windows.h>
#include <psapi.h>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
#include <vector>
static size_t Private() {
    PROCESS_MEMORY_COUNTERS_EX c{}; c.cb = sizeof c;
    GetProcessMemoryInfo(GetCurrentProcess(), (PROCESS_MEMORY_COUNTERS*)&c, sizeof c);
    return c.PrivateUsage;
}
static size_t Pool() { size_t a, b, c, d; af::deviceMemInfo(&a, &b, &c, &d); return a; }
template <class F> void Phase(const char* name, F f) {
    af::sync(); af::deviceGC(); Sleep(500);
    const double mb = 1048576.0;
    const auto outside = [&] { return ((double)Private() - (double)Pool()) / mb; };
    const double idle = outside();
    std::atomic<bool> stop{false}; std::atomic<size_t> peak{0};
    std::thread t([&] { while (!stop) { size_t p = Private(); if (p > peak) peak = p; Sleep(5); } });
    f(); af::sync(); const double pool = Pool() / mb; Sleep(10); stop = true; t.join();
    printf("%-34s outside ArrayFire's count: idle %5.0f MB, at the peak %5.0f MB\n", name, idle, peak / mb - pool);
    fflush(stdout);
}
int main(int argc, char** argv) try {
    af::setBackend(AF_BACKEND_OPENCL); af::setDevice(argc > 1 ? atoi(argv[1]) : 0);
    const int n = argc > 2 ? atoi(argv[2]) : 4096, layers = argc > 3 ? atoi(argv[3]) : 8, rows = 256;
    af::info(); printf("%d layers of %d x %d (%.0f MB each)\n", layers, n, n, n * double(n) * 4 / 1048576);
    std::vector<af::array> w, g(layers);
    for (int i = 0; i < layers; ++i) { w.push_back(af::randu(n, n)); w.back().eval(); }
    const af::array x = af::randu(rows, n), dy = af::randu(rows, n); x.eval(); dy.eval(); af::sync();
    for (int round = 0; round < 3; ++round) for (const int mode : {0, 1, 2}) {
        const bool wait = mode == 0;
        const std::string tail = wait ? " (wait after each)" : mode == 1 ? " (no waiting)" : " (DeviceMatMul)";
        const auto mul = mode == 2 ? &cyxwiz::DeviceMatMul : +[](const af::array& a, const af::array& b, af::matProp p, af::matProp q) { return af::matmul(a, b, p, q); };
        Phase(("forward" + tail).c_str(), [&] { for (auto& m : w) { af::array y = mul(x, m, AF_MAT_NONE, AF_MAT_NONE); y.eval(); if (wait) af::sync(); } });
        Phase(("input gradient" + tail).c_str(), [&] { for (auto& m : w) { af::array d = mul(dy, m, AF_MAT_NONE, AF_MAT_TRANS); d.eval(); if (wait) af::sync(); } });
        Phase(("weight gradient" + tail).c_str(), [&] { for (int i = 0; i < layers; ++i) { g[i] = mul(dy, x, AF_MAT_TRANS, AF_MAT_NONE); g[i].eval(); if (wait) af::sync(); } });
        for (auto& a : g) a = af::array();
    }
} catch (const af::exception& e) { printf("ArrayFire: %s\n", e.what()); return 1; }
