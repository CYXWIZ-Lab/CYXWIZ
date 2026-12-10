# ArrayFire backends: the sign of -0, NaN through max / min, and the same bits on a rerun

A standalone probe of three ArrayFire behaviours the CyxWiz tests met on an Intel Iris Xe
(2026-12-07). It depends on ArrayFire only.

## What it checks

- **Signed zero.** IEEE 754 and PyTorch give `sin(-0) = -0` and `sqrt(-0) = -0`. The probe runs
  `sin`, `sqrt`, `x * 1` and `copy` on `{-0, +0}`, and `sin` on the zeros of
  `{-inf, -1, -0, 0, 1, inf, NaN}` (as the CyxWiz contract test has them), and reports the sign of
  each result.
- **NaN through max and min.** PyTorch's `clamp`, `maximum` and `minimum` keep NaN. The probe runs
  `af::max(NaN, -0.5)`, `af::min(NaN, 0.5)`, `min(max(NaN, -0.5), 0.5)` (CyxWiz's `Tensor::Clip`)
  and `af::clamp(NaN, -0.5, 0.5)`.
- **The same bits on a rerun.** The same matrix products (`a^T b` with a 256-row K, `a b^T`) and
  sums (of 65,536 values, along each dimension) run 20 times on the same inputs; every result must
  have the bits of the first.

## Run

```text
cmake -S . -B build -DArrayFire_DIR=<ArrayFire>/cmake
cmake --build build --config Release
build/Release/oneapi_signed_zero_probe oneapi     (or cpu, cuda, opencl)
```

It prints one line per check and exits 1 when a check is wrong.

## Results

ArrayFire 3.10.0, Windows 11, 2026-12-09.

| Check | CPU (i5-1135G7, and a second Windows PC) | OpenCL, Intel Iris Xe | oneAPI, Intel Iris Xe |
| --- | --- | --- | --- |
| `sin(-0)` | -0 | **+0** | **+0** |
| `sin(-0)` among inf and NaN | -0 | **+0** | **+0** |
| `sqrt(-0)`, `-0 * 1`, `copy(-0)` | -0 | -0 | -0 |
| `max(NaN, -0.5)` | NaN | **-0.5** | **-0.5** |
| `min(NaN, 0.5)` | NaN | **0.5** | **0.5** |
| `min(max(NaN, -0.5), 0.5)`, `clamp(NaN, -0.5, 0.5)` | NaN | **-0.5** | **-0.5** |
| `matmul(a^T, b)` 64x64, 20 runs | same bits | same bits | **19 of 19 reruns differ** (up to 7.6e-6) |
| `matmul(a, b^T)` 256x256, sums | same bits | same bits | same bits |

NVIDIA GPUs are not checked yet.

## Effect in CyxWiz

- `tests/unit/test_tensor_elementwise_contract.cpp` (finite extremes): on an Intel GPU a `+0` from
  `sin(-0)` is a warning, not a failure; elsewhere it fails.
- **NaN through max and min** made a NaN that reached a Clip step come out as the bound, and ReLU,
  ReLU6, Leaky ReLU, ELU, SELU and PReLU turn it into 0, on Intel GPUs. CyxWiz now bounds values
  through `cyxwiz-backend/src/algorithms/arrayfire_nan_bounds.h` (`MaxKeepingNaN`, `MinKeepingNaN`,
  `ClampKeepingNaN`), which keep NaN on every device; the elementwise contract's "Bounded
  activations keep NaN like PyTorch on every device" case checks it. Use those helpers, not
  `af::max` / `af::min`, wherever one side is a scalar bound.
- The sign of a zero from `sin` changes no result CyxWiz shows (only `1/x` or `atan2` of that exact
  zero would differ).
- `cyxwiz-engine/tests/test_ppo_trainer.cpp`: two runs with the same seeds agree bit for bit on the
  CPU and OpenCL, and closely on oneAPI, whose `a^T b` product differs in the last bits from run
  to run. `docs/concepts/seeds-and-reproducibility.md` says so.
