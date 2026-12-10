# OpenCL and oneAPI: an index array that is a slice is read from its start

A standalone reproducer for an ArrayFire 3.10.0 bug on the OpenCL and oneAPI backends. It depends
on ArrayFire only. ArrayFire 3.10.1 fixes it (commit `077b8b1d9`, "oneapi, opencl: apply array
offsets when indexing with views"), the same commit that fixes
[arrayfire/arrayfire#3733](https://github.com/arrayfire/arrayfire/issues/3733)
(`../oneapi_slice_index`). After an ArrayFire update, run the probe with `opencl` and `oneapi`.

## Summary

When an index array is itself a slice with a non-zero offset, and its type is already `u32`,
indexing with it reads the indices from the start of the underlying array:

```cpp
const af::array data = af::range(af::dim4(100), 0, f32);  // 0 .. 99
unsigned p[16];
for (unsigned k = 0; k < 16; ++k) p[k] = 90 - 5 * k;      // 90 85 80 ... 15
const af::array perm(16, p);
const af::array part = perm(af::seq(8, 11));              // 50 45 40 35
af_print(data(part));              // OpenCL, oneAPI: 90 85 80 75   expected: 50 45 40 35
af_print(af::lookup(data, part));  // 50 45 40 35 on every backend
```

The same happens for `matrix(part, af::span)`, for a slice of the indices `af::sort` returns, and
for assignment (`target(part) = values`). The CPU and CUDA backends are right. Index arrays of
another type are cast first, which makes a fresh array, so they are right too; so are slices that
start at offset 0 of a 1-D array.

A typical place to meet it: cutting minibatches out of a shuffled order,
`rows(order(af::seq(start, end)), af::span)`.

## What to write instead

- `af::lookup(data, part, 0)` for reads, or
- `part.copy()` as the index (reads and assignments).

`part.as(u32)` is not enough when `part` is already `u32`: it does not make a copy.

## Output, ArrayFire 3.10.0, Intel Iris Xe (2026-12-09)

```
ArrayFire v3.10.0 (OpenCL, 64-bit Windows, build 492718b5a)
data slice, view(idx)                        ok    got 10 11 12 13  want 10 11 12 13
index slice, data(perm_view)                 WRONG got 90 85 80 75  want 50 45 40 35
index slice, lookup(data, perm_view)         ok    got 50 45 40 35  want 50 45 40 35
index slice, matrix(perm_view, span)         WRONG got 90 85 80 75  want 50 45 40 35
sort's index slice, data(order_view)         WRONG got 35 1 33 26  want 5 23 27 17
assign through index slice                   WRONG got 75 80 85 90  want 35 40 45 50
assign into a data slice by idx              ok    got 1 1 1 1  want 1 1 1 1
some checks WRONG
```

On oneAPI the first line is wrong as well (`got 0 1 2 3`); on the CPU backend every line is ok.

## Build and run

```
cmake -S . -B build -DArrayFire_DIR=<ArrayFire>/cmake
cmake --build build --config Release
build/Release/index_array_slice_probe opencl
```
