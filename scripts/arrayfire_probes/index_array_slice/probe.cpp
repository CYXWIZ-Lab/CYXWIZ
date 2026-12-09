// Reproducer for an ArrayFire 3.10.0 bug on the OpenCL and oneAPI backends
// (found 2026-12-09 on an Intel Iris Xe). Depends on ArrayFire only.
//
// An index array that is itself a slice with a non-zero offset, such as
// perm(af::seq(8, 11)) with perm holding u32 indices, is read from the start
// of perm's buffer when it is used as an index: data(part), matrix(part,
// af::span) and target(part) = v use perm's first elements. af::lookup(data,
// part) and data(part.copy()) are right, as are the CPU and CUDA backends.
// ArrayFire 3.10.1 fixes it (commit 077b8b1d9, "oneapi, opencl: apply array
// offsets when indexing with views"), together with the data-slice case of
// ../oneapi_slice_index, which is the first check here.
//
//   index_array_slice_probe [cpu|cuda|opencl|oneapi]
//
// Prints one line per check and exits 1 if any check is wrong.

#define NOMINMAX
#include <arrayfire.h>

#include <cstdio>
#include <cstring>

namespace {

int failures = 0;

void Check(const char* what, const af::array& got, const af::array& want) {
    const bool same = got.elements() == want.elements() &&
                      af::allTrue<bool>(af::flat(got).as(f32) == af::flat(want).as(f32));
    float g[4] = {0, 0, 0, 0}, w[4] = {0, 0, 0, 0};
    af::flat(got)(af::seq(0, 3)).as(f32).host(g);
    af::flat(want)(af::seq(0, 3)).as(f32).host(w);
    std::printf("%-44s %-5s got %g %g %g %g  want %g %g %g %g\n", what, same ? "ok" : "WRONG", g[0], g[1], g[2], g[3],
                w[0], w[1], w[2], w[3]);
    if (!same) ++failures;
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
            else return 2;
        }
        af::info();
        const af::array data = af::range(af::dim4(100), 0, f32);  // 0 .. 99
        const af::array view = data(af::seq(10, 29));             // 10 .. 29
        const af::array copy = view.copy();
        const unsigned i[4] = {0, 1, 2, 3};
        const af::array idx(4, i);

        // 1. A data slice indexed by an index array (the reported case)
        Check("data slice, view(idx)", view(idx), copy(idx));

        // 2. An index array that is itself a slice (u32, offset 8)
        unsigned p[16];
        for (unsigned k = 0; k < 16; ++k) p[k] = 90 - 5 * k;      // 90 85 80 ... 15
        const af::array perm(16, p);
        const af::array perm_view = perm(af::seq(8, 11));         // 50 45 40 35
        const af::array perm_copy = perm_view.copy();
        Check("index slice, data(perm_view)", data(perm_view), data(perm_copy));
        Check("index slice, lookup(data, perm_view)", af::lookup(data, perm_view), af::lookup(data, perm_copy));

        // 3. Rows of a matrix picked by an index slice (a minibatch from a shuffled order)
        const af::array matrix = af::moddims(af::range(af::dim4(300), 0, f32), 100, 3);
        Check("index slice, matrix(perm_view, span)", matrix(perm_view, af::span), matrix(perm_copy, af::span));

        // 4. An index slice from a sort's indices (u32), as a shuffle makes them
        af::array sorted, order;
        af::sort(sorted, order, af::randu(64), 0);
        const af::array order_view = order(af::seq(32, 35));
        const af::array order_copy = order_view.copy();
        Check("sort's index slice, data(order_view)", data(order_view), data(order_copy));

        // 5. Assignment through an index slice
        af::array a = af::constant(0.0f, 100), b = af::constant(0.0f, 100);
        const af::array ones = af::constant(1.0f, 4);
        a(perm_view) = ones;
        b(perm_copy) = ones;
        Check("assign through index slice", af::where(a > 0).as(f32), af::where(b > 0).as(f32));

        // 6. Assignment into an array that is a data slice, through an index array
        af::array v = data(af::seq(10, 29));
        af::array w = v.copy();
        v(idx) = ones;
        w(idx) = ones;
        Check("assign into a data slice by idx", v, w);
    } catch (const af::exception& e) {
        std::fprintf(stderr, "ArrayFire error: %s\n", e.what());
        return 2;
    }
    std::printf("%s\n", failures == 0 ? "all checks ok" : "some checks WRONG");
    return failures == 0 ? 0 : 1;
}
