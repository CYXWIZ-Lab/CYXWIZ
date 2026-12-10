// Reproducer for an ArrayFire 3.10.0 bug on the OpenCL backend (found
// 2026-12-10 on an NVIDIA GeForce GTX 1050 Ti). Depends on ArrayFire only.
//
// When a JIT evaluation throws on OpenCL (here: a constant far larger than
// the device, whose allocation fails at the kernel launch with
// CL_MEM_OBJECT_ALLOCATION_FAILURE), every later JIT evaluation on the same
// thread fails with "OpenCL Error (-51): Invalid Argument Size when calling
// clSetKernelArg", or crashes. Other threads are not affected.
//
// Cause, in src/backend/opencl/jit.cpp, evalNodes: the thread_local
// containers nodes, full_nodes, full_ids and output_ids are cleared only at
// the end of the function, after enqueueNDRangeKernel. An exception from the
// kernel build, setArg or the launch skips the clear, so the next evaluation
// on the thread builds its kernel from the stale nodes as well (dangling
// pointers to freed nodes). Unchanged on ArrayFire master (2026-12-10).
//
//   opencl_failed_eval_state_probe [cpu|cuda|opencl] [rows] [cols]
//
// Prints one line per step and exits 1 if an evaluation after the failure
// fails. The default size (2e12 x 7 float32, 56 TB) fails on any device.

#define NOMINMAX
#include <arrayfire.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <thread>

namespace {

bool Evaluate(const char* what, const std::function<af::array()>& make) {
    try {
        af::array a = make();
        a.eval();
        af::sync();
        std::printf("%-46s ok\n", what);
        return true;
    } catch (const af::exception& e) {
        const std::string message = e.what();
        const size_t second_line = message.find('\n', message.find('\n') + 1);
        std::printf("%-46s threw: %s\n", what, message.substr(0, second_line).c_str());
        return false;
    }
}

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);  // a crash keeps the lines before it
    af::Backend backend = AF_BACKEND_OPENCL;
    if (argc > 1) {
        const char* name = argv[1];
        if (!std::strcmp(name, "cpu")) backend = AF_BACKEND_CPU;
        else if (!std::strcmp(name, "cuda")) backend = AF_BACKEND_CUDA;
        else if (!std::strcmp(name, "opencl")) backend = AF_BACKEND_OPENCL;
        else return 2;
    }
    const long long rows = argc > 2 ? std::atoll(argv[2]) : 2000000000000LL;
    const long long cols = argc > 3 ? std::atoll(argv[3]) : 7;
    try {
        af::setBackend(backend);
        af::info();
    } catch (const af::exception& e) {
        std::fprintf(stderr, "ArrayFire error: %s\n", e.what());
        return 2;
    }
    const auto six_zeros = [] { return af::constant(0.0, af::dim4(6), f32); };
    if (!Evaluate("a small constant", six_zeros)) return 2;
    if (Evaluate("a constant larger than the device", [&] { return af::constant(0.0, af::dim4(rows, cols), f32); })) {
        std::printf("the large constant fitted: nothing to show at this size\n");
        return 2;
    }
    // Another thread first: a crash on this thread would hide its answer
    bool other_ok = false;
    std::thread other([&] {
        af::setBackend(backend);
        other_ok = Evaluate("[another thread] a small constant", six_zeros);
    });
    other.join();
    const bool after_ok = Evaluate("[this thread] a small constant", six_zeros);
    const bool again_ok = Evaluate("[this thread] a small constant again", six_zeros);
    const bool wrong = !after_ok || !again_ok;
    std::printf("%s\n", wrong ? "WRONG: this thread no longer evaluates after one failed evaluation"
                              : "ok: evaluations after the failure run");
    return wrong ? 1 : (other_ok ? 0 : 2);
}
