# Known issues

Problems we know about in CyxWiz Studio, mostly in the GPU runtimes it builds on: what you see,
which devices are affected, and what to do. Each entry says whether CyxWiz already works around it.
This file ships with every release package, next to `LICENSE`.

Last updated: 2026-12-09.

## GPU runtimes

### ArrayFire oneAPI: indexed min / max along rows return wrong results

- **Affects:** the oneAPI compute route (Intel GPUs), ArrayFire 3.10.0. Seen on Intel Iris Xe.
  OpenCL on the same Intel GPU, NVIDIA CUDA, and the CPU route are not affected.
- **What happens:** ArrayFire's `af::max(value, index, in, 1)` and `af::min(value, index, in, 1)`
  look at only part of each row when the array has few rows. They return a wrong maximum or minimum
  and the wrong position.
- **Effect in CyxWiz:** none. CyxWiz does these reductions along the other dimension, which is
  correct on every route.
  - Covered: KNN, logistic regression, naive Bayes and SVM predictions; GMM and k-means cluster
    labels; PCA component signs.
  - A source check in the test suite stops new code from calling the affected form.
- **If you write your own ArrayFire code** (Python scripts, plugins): avoid
  `af::max` / `af::min` with indices along dim 1 on oneAPI. Transpose so you reduce along dim 0.
- **Status:** reported upstream as
  [arrayfire/arrayfire#3732](https://github.com/arrayfire/arrayfire/issues/3732).
  The reproducer is in the source repository: `scripts/arrayfire_probes/oneapi_indexed_ops`.

### ArrayFire oneAPI: indexing a slice with an index array ignores the slice's offset

- **Affects:** the oneAPI compute route, ArrayFire 3.10.0. Seen on Intel Iris Xe. OpenCL on the
  same GPU, CUDA and the CPU route are not affected.
- **What happens:** for a 1-D slice that starts at a non-zero offset, such as
  `data(af::seq(10, 29))`, indexing it with an index array (`slice(idx)`) returns elements
  counted from the start of the whole array. `af::lookup(slice, idx)` is right.
- **Effect in CyxWiz:** word2vec training (Word Embeddings) uses `af::lookup` there, so it trains
  the same on oneAPI as elsewhere. The parity suites (classic ML, clustering, data transforms,
  dimensionality reduction, linear algebra, ROC / PR, word vectors) pass on oneAPI.
- **If you write your own ArrayFire code** for oneAPI: index slices with `af::lookup`, or
  `copy()` the slice first.
- **Status:** reported upstream as
  [arrayfire/arrayfire#3733](https://github.com/arrayfire/arrayfire/issues/3733) and fixed in
  ArrayFire 3.10.1. CyxWiz still ships ArrayFire 3.10.0, so the workaround stays for now.
  The reproducer is in the source repository: `scripts/arrayfire_probes/oneapi_slice_index`.

### ArrayFire OpenCL and oneAPI: an index array that is a slice is read from its start

- **Affects:** the OpenCL and oneAPI compute routes, ArrayFire 3.10.0. Seen on Intel Iris Xe.
  CUDA and the CPU route are not affected.
- **What happens:** when an index array is itself a slice with a non-zero offset, such as
  `order(af::seq(8, 11))` with `order` holding unsigned indices, using it as an index
  (`data(part)`, `matrix(part, af::span)`, `target(part) = values`) takes the indices from the
  start of the whole index array. `af::lookup(data, part)` is right.
- **Effect in CyxWiz:** none found. CyxWiz picks rows with `af::lookup` wherever the index is a
  slice (minibatches cut from a shuffled order in GloVe and PPO training, k-means' first centres).
- **If you write your own ArrayFire code** (Python scripts, plugins): use `af::lookup`, or
  `copy()` the index slice first. A typical place to meet it is cutting minibatches out of a
  shuffled order.
- **Status:** fixed in ArrayFire 3.10.1 by the same change as the issue above. CyxWiz still ships
  ArrayFire 3.10.0. The reproducer is in the source repository:
  `scripts/arrayfire_probes/index_array_slice`.

### oneAPI does not run on Intel UHD 630

- **Affects:** the oneAPI route on older Intel integrated graphics (UHD 630, 8th/9th generation Core).
- **What happens:** the oneAPI runtime fails while it activates the device, before any work runs.
  The machine's other routes are unaffected.
- **What to do:** use OpenCL, which the Engine recommends on Intel GPUs and which is verified on the
  UHD 630.

## Precision

### GPUs without float64 compute analysis in float32

- **Affects:** GPUs without double-precision support, for example Intel Iris Xe (OpenCL and oneAPI).
- **What happens:** classic ML, clustering, data transforms, dimensionality reduction and linear
  algebra run in float32 there instead of float64. Results agree with the scikit-learn / PyTorch
  references to float32 precision (5e-5 relative), not to 1e-8. Iterative and chaotic methods agree
  less closely (for example t-SNE).
- **What to do:** for float64 results, choose a device that has it (NVIDIA CUDA or OpenCL, or the
  CPU route). The usage docs in the source repository (`docs/usage/`) give the tolerances for each
  feature.

## Text

### Right-to-left text is joined only in the dashboard and plots

- **Affects:** Arabic (and Hebrew) text in data.
- **What happens:** the Dashboard and plots (Plot window, plot cards) draw Arabic with its letters
  joined and in right-to-left order. Other windows (Table Viewer, Data Studio, Properties, the
  Script Editor) show the Arabic letters one by one, unjoined and left to right. Hebrew letters
  have no font yet and show as "?".
- **What to do:** read Arabic values in a dashboard or plot; the data itself is unchanged.
- **Status:** the other windows are to follow.

## Tools

### Regular expressions: ^ and $ may match at every line on Windows without Multiline

- **Affects:** Windows builds made with Visual Studio 2022 (MSVC toolset 14.44 or older). Builds
  made with Visual Studio 2026 (toolset 14.50), macOS and Linux are not affected.
- **What happens:** in Tools > Utilities > Regex Tester, the Regex Tester node and `pycyxwiz.utilities`, `^` and `$` match at
  the start and end of every line even when Multiline is off. That compiler's regex library has
  no separate multiline mode. With Multiline on, every build behaves the same.
- **What to do:** to match only the start or end of the whole text, use a pattern that does not
  rely on `^` / `$` (for example check the first match's position), or use a Python script
  (`re` without `re.M`).
- **Status:** open; builds are to move to the newer compiler.

## Reporting a new issue

Open an issue with:
- the device and compute route (Preferences > Devices);
- the CyxWiz version;
- what you expected and what you saw.

If you build from source, run the ArrayFire reproducers in `scripts/arrayfire_probes/` and include
their output.
