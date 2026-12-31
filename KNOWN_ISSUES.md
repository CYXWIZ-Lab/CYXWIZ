# Known issues

The full list, with the affected devices, the details and the status of each entry, is in the
CyxWiz documentation: `docs/known-issues.md` in the source repository
(https://github.com/CYXWIZ-Lab/CYXWIZ/blob/HEAD/docs/known-issues.md). This file ships with every
release package, next to `LICENSE`, so the short list below is here when you are offline.

Last updated: 2026-12-27.

## GPU runtimes

- **oneAPI: training can give wrong results or stop** (Intel Iris Xe, oneAPI, ArrayFire 3.10.0).
  A longer run can stop with "Internal error:998", and a calculation can give wrong values without an
  error. Verify can still pass. Train on OpenCL, which the Engine recommends on Intel GPUs, or on the
  CPU.
- **ArrayFire oneAPI: indexed min / max along rows return wrong results** (Intel GPUs, oneAPI,
  ArrayFire 3.10.0). No effect in CyxWiz. In your own ArrayFire code on oneAPI, reduce along dim 0
  instead of dim 1. Upstream: arrayfire/arrayfire#3732.
- **ArrayFire oneAPI: indexing a slice with an index array ignores the slice's offset** (Intel
  GPUs, oneAPI, ArrayFire 3.10.0). No effect in CyxWiz. In your own code, use `af::lookup` or
  `copy()` the slice first. Upstream: arrayfire/arrayfire#3733, fixed in ArrayFire 3.10.1; CyxWiz
  still ships 3.10.0.
- **ArrayFire oneAPI: a real Fourier transform queued behind other work can return garbage** (Intel
  GPUs, oneAPI, ArrayFire 3.10.0). No effect in CyxWiz, which waits for the device first. In your own
  code, call `af::sync()` before `af::fftR2C`.
- **ArrayFire OpenCL and oneAPI: an index array that is a slice is read from its start** (Intel
  GPUs, OpenCL and oneAPI, ArrayFire 3.10.0). No effect found in CyxWiz. In your own code, use
  `af::lookup` or `copy()` the index slice first, for example when you cut minibatches out of a
  shuffled order. Fixed in ArrayFire 3.10.1; CyxWiz still ships 3.10.0.
- **ArrayFire OpenCL: after one failed calculation, the next ones fail too** (OpenCL, ArrayFire
  3.10.0, seen on a GeForce GTX 1050 Ti). After an out-of-memory or another device error, later
  calculations in the same task fail with "OpenCL Error (-51): Invalid Argument Size" or the Engine
  closes. A replay buffer too large for the device is now refused before the GPU is asked. If the
  error keeps coming back, save and restart the Engine.
- **GPUs: maximum, minimum and Clip turn NaN into a number** (CUDA, OpenCL and oneAPI, ArrayFire
  3.10.0, seen on a GTX 1050 Ti, Iris Xe and UHD 630). A NaN that reaches a Clip step comes out as the bound, and one that
  reaches ReLU comes out as 0, where the CPU route shows NaN. Check the data for missing values, or
  run once on the CPU route. Not worked around yet.
- **oneAPI does not run on Intel UHD 630.** Use OpenCL on that GPU; the Engine recommends it on
  Intel GPUs.

## Precision

- **GPUs without float64 compute analysis in float32** (for example Intel Iris Xe). Results agree
  with the references to float32 precision. For float64, use NVIDIA CUDA or OpenCL, or the CPU.

## Text

- **Right-to-left text is joined only in the dashboard and plots.** Read Arabic values in a
  dashboard or plot; Hebrew letters show as "?". The data itself is unchanged.

## Code export

- **TensorFlow, Keras and PyCyxWiz code can describe a different network than the graph** (the Code
  button): some layers are left out or written with fixed settings, and the training uses Adam and
  a cross-entropy on raw scores whatever the graph's loss node is (TensorFlow and Keras also an
  input shape of 784), so a regression (MSE, L1, Huber) or binary (BCE) graph gets the wrong loss.
  Set the loss, optimizer and input shape in the exported script, or export PyTorch, which writes
  the graph's own loss, optimizer and scheduler. The full list is in the documentation's known
  issues.
- **PyCyxWiz code's training loop does not run** (it calls names pycyxwiz does not have). Keep the
  exported model and write the loop as the Python library's training-loop guide shows.

## Data pipeline

- **Clustering and most classic model nodes learn from every row, the Validation and Test rows
  too** (K-Means, DBSCAN, Hierarchical Clustering, GMM Clustering, Linear Regression, Polynomial
  Regression, Naive Bayes, KNN, Logistic Regression, SVM Classifier, SVM Regressor). Placed before a
  Data Split, their scores on the Validation and Test rows read better than new data would; Compile
  warns. Put them after the Data Split. The Decision Tree, Random Forest, Gradient Boosting and Cox
  Model learn from the Train rows.

## Tools

- **Regular expressions: `^` and `$` may match at every line on Windows without Multiline** (Windows
  builds made with Visual Studio 2022, MSVC toolset 14.44 or older). Affects Tools > Utilities > Regex
  Tester, the Regex Tester node and `pycyxwiz.utilities`. To match only the start or end of the whole
  text, do not rely on `^` / `$`, or use Python's `re` without `re.M`.

## Reporting a new issue

Open an issue with the device and compute route (Preferences > Devices), the CyxWiz version
(Help > About CyxWiz..., Copy details), and what you expected and what you saw.
