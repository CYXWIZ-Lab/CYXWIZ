---
title: Known issues
description: Problems we know about in the Engine and the GPU runtimes it builds on, the devices affected, and what to do.
type: reference
area: general
audience: user
status: stable
since: 1.0.7
owner: general
last_reviewed: 2026-12-31
related:
  - troubleshooting/index.md
  - troubleshooting/gpu-and-drivers.md
  - concepts/numerical-accuracy.md
  - install/gpu-packs.md
redirect_from: []
---

Problems we know about in CyxWiz, most of them in the GPU runtimes it
builds on: what you see, which devices are affected, and what to do. Each
entry says whether CyxWiz already works around it. A short list of
the most common of them ships in every release package as `KNOWN_ISSUES.md`, next to
`LICENSE`; **Help > Known Issues** opens it.

An entry is removed when its fix ships. Problems that are not bugs but
limits of a feature are described on the feature's page.

## Training

### Earlier text runs can have shuffled splits

Earlier builds could miss the selected text label before tokenization.
An affected run requested stratification but assigned rows by shuffling.
The total sizes can still be correct. Reopening a run preserves its
original assignments.

In the current build, start a new training run with the source label
selected. [Check the new split evidence](tutorials/studio-debugger-sample-trace.md#check-split-evidence)
before comparing it with an older run.

## GPU runtimes

### OpenCL on macOS (Intel GPU): the provider's fused small networks give wrong results

- **Affects:** the OpenCL compute route on macOS with an Intel GPU (Apple's
  OpenCL 1.2 runtime; seen on an Intel Iris Pro, driver dated 2022). CPU
  training on the same Mac is not affected. Not seen on Windows or Linux.
- **What happens:** Verify's check of the OpenCL provider's **RL networks
  (fused MLP)** operation returns values that differ from ArrayFire's by
  about the size of the values themselves (largest difference 1.03, limit
  0.0001). The provider's other operations (attention, convolution,
  recurrent layers, the joint Adam step, the PPO kernels) pass.
- **Effect in CyxWiz:** none on results. Verify sees the failure and leaves
  the provider out on that device for the fused small networks only; the RL
  trainers' networks run on ArrayFire instead, which is slower. The
  operations that passed still run on the provider. Preferences > Devices
  shows the failed check under the route's **GPU provider** line.
- **What to do:** nothing; the Mac's CPU route is as fast as its GPU route
  for training on this hardware. Apple no longer develops OpenCL.
- **Workaround in CyxWiz:** the per-operation veto described above.

### oneAPI verification can fail during random initialization

On Intel UHD Graphics 630 with driver `31.0.101.2140` and ArrayFire 3.10.0,
the Engine can detect the device but fail verification when the Intel
graphics compiler builds a random-number operation. The isolated check
can stop before model initialization. In **File > Preferences... > Devices**,
verify another route such as OpenCL or CPU before training.

### oneAPI: training can give wrong results or stop

- **Affects:** the oneAPI compute route, ArrayFire 3.10.0. Seen on Intel
  Iris Xe. OpenCL on the same GPU trains the same graphs correctly.
- **What happens:** a run stops with "ArrayFire Exception (Internal
  error:998)" and "UR_RESULT_ERROR_IN_EVENT_LIST_EXEC_STATUS" or
  "UR_RESULT_ERROR_OUT_OF_RESOURCES", some epochs in. Now and then a
  calculation gives wrong values without an error: preparing audio features
  once gave one wrong recording. Of the Engine's 48 audio and speech tests,
  five stop this way on oneAPI and one gets wrong values; none does on
  OpenCL.
- **Effect in CyxWiz:** only when you choose the oneAPI route yourself.
  Verify can pass, because its checks are short. The Engine does not suggest
  oneAPI: the recommended route, **Use fastest route** and the replacement
  offered when a route fails leave it out.
- **What to do:** train on **OpenCL**, which **File > Preferences... >
  Devices** recommends on Intel GPUs, or on the CPU. Train again on one of
  them if a result came from oneAPI.
- **Workaround in CyxWiz:** none yet. The cause is not known; it may be in
  ArrayFire's oneAPI back end or in the driver.

### ArrayFire oneAPI: indexed min and max along rows return wrong results

- **Affects:** the oneAPI compute route (Intel GPUs), ArrayFire 3.10.0. Seen
  on Intel Iris Xe. OpenCL on the same Intel GPU, NVIDIA CUDA and the CPU
  route are not affected.
- **What happens:** ArrayFire's `af::max(value, index, in, 1)` and
  `af::min(value, index, in, 1)` look at only part of each row when the
  array has few rows. They return a wrong maximum or minimum and the wrong
  position.
- **Effect in CyxWiz:** none. CyxWiz does these reductions along the other
  dimension, which is correct on every route. Covered: KNN, logistic
  regression, naive Bayes and SVM predictions; GMM and k-means cluster
  labels; PCA component signs. A source check in the test suite stops new
  code from calling the affected form.
- **If you write your own ArrayFire code** (Python scripts, plugins): avoid
  `af::max` and `af::min` with indices along dim 1 on oneAPI. Transpose so
  you reduce along dim 0.
- **Status:** reported upstream as
  [arrayfire/arrayfire#3732](https://github.com/arrayfire/arrayfire/issues/3732).
  The reproducer is in the source repository:
  `scripts/arrayfire_probes/oneapi_indexed_ops`.

### ArrayFire oneAPI: indexing a slice with an index array ignores the slice's offset

- **Affects:** the oneAPI compute route, ArrayFire 3.10.0. Seen on Intel
  Iris Xe. OpenCL on the same GPU, CUDA and the CPU route are not affected.
- **What happens:** for a 1-D slice that starts at a non-zero offset, such
  as `data(af::seq(10, 29))`, indexing it with an index array
  (`slice(idx)`) returns elements counted from the start of the whole array.
  `af::lookup(slice, idx)` is right.
- **Effect in CyxWiz:** none. Word2vec training (Word Embeddings) uses
  `af::lookup` there, so it trains the same on oneAPI as elsewhere. The
  parity suites (classic ML, clustering, data transforms, dimensionality
  reduction, linear algebra, ROC and PR, word vectors) pass on oneAPI.
- **If you write your own ArrayFire code** for oneAPI: index slices with
  `af::lookup`, or `copy()` the slice first.
- **Status:** reported upstream as
  [arrayfire/arrayfire#3733](https://github.com/arrayfire/arrayfire/issues/3733)
  and fixed in ArrayFire 3.10.1. CyxWiz still ships ArrayFire 3.10.0, so
  the workaround stays for now. The reproducer is in the source repository:
  `scripts/arrayfire_probes/oneapi_slice_index`.

### ArrayFire oneAPI: a real Fourier transform queued behind other work can return garbage

- **Affects:** the oneAPI compute route, ArrayFire 3.10.0. Seen on Intel
  Iris Xe. OpenCL on the same GPU is not affected.
- **What happens:** `af::fftR2C` started while earlier work still runs on the
  device sometimes returns wrong values for its whole batch, without an
  error. It can also end in "UR_RESULT_ERROR_OUT_OF_RESOURCES" and a reset
  of the display driver.
- **Effect in CyxWiz:** none. The Engine waits for the device to finish
  before each transform on oneAPI.
- **If you write your own ArrayFire code** for oneAPI: call `af::sync()`
  before a real transform, or use the complex transform (`af::fft`).

### ArrayFire OpenCL and oneAPI: an index array that is a slice is read from its start

- **Affects:** the OpenCL and oneAPI compute routes, ArrayFire 3.10.0. Seen
  on Intel Iris Xe. CUDA and the CPU route are not affected.
- **What happens:** when an index array is itself a slice with a non-zero
  offset, such as `order(af::seq(8, 11))` with `order` holding unsigned
  indices, using it as an index (`data(part)`, `matrix(part, af::span)`,
  `target(part) = values`) takes the indices from the start of the whole
  index array. `af::lookup(data, part)` is right.
- **Effect in CyxWiz:** none found. CyxWiz picks rows with `af::lookup`
  wherever the index is a slice (minibatches cut from a shuffled order in
  GloVe and PPO training, k-means' first centres).
- **If you write your own ArrayFire code** (Python scripts, plugins): use
  `af::lookup`, or `copy()` the index slice first. A typical place to meet
  it is cutting minibatches out of a shuffled order.
- **Status:** fixed in ArrayFire 3.10.1 by the same change as the issue
  above. CyxWiz still ships ArrayFire 3.10.0. The reproducer is in the
  source repository: `scripts/arrayfire_probes/index_array_slice`.

### ArrayFire OpenCL: after one failed calculation, the next ones fail too

- **Affects:** the OpenCL compute route, ArrayFire 3.10.0. Seen on an
  NVIDIA GeForce GTX 1050 Ti. CUDA and the CPU route are not affected.
- **What happens:** when one GPU calculation fails on OpenCL (for example
  the device runs out of memory, or the driver refuses to build a GPU
  program), every later calculation in the same task fails with
  "OpenCL Error (-51): Invalid Argument Size when calling clSetKernelArg",
  or the Engine closes. Calculations in other tasks are not affected.
- **Effect in CyxWiz:** a replay buffer too large for the device (SAC, TD3
  and DQN nodes) is now refused before anything is asked of the GPU, with
  "does not fit on the training device", and the device keeps working.
  Each reinforcement-learning run has its own task, so such a run that
  stopped with a device error does not break the next one.
- **What to do:** if "OpenCL Error (-51)" keeps coming back after an
  out-of-memory or another device error, save your project and restart the
  Engine. In your own ArrayFire code on OpenCL, do not ask for arrays far
  larger than the device's memory.
- **Status:** not yet reported upstream; ArrayFire's current code has the
  same fault. The reproducer is in the source repository:
  `scripts/arrayfire_probes/opencl_failed_eval_state`.

### GPUs: maximum, minimum and Clip turn NaN into a number

- **Affects:** CUDA, OpenCL and oneAPI, ArrayFire 3.10.0. Seen on an NVIDIA
  GTX 1050 Ti (CUDA and OpenCL), Intel Iris Xe and Intel UHD 630. The CPU
  route is not affected.
- **What happens:** ArrayFire's `af::max` and `af::min` of NaN and a number
  give the number there, where PyTorch, IEEE 754 and the CPU route give NaN.
  On Intel GPUs `sin(-0)` also gives `+0` instead of `-0`.
- **Effect in CyxWiz:** a NaN that reaches a **Clip** step comes out as the
  bound, and one that reaches ReLU (also ReLU6 and Leaky ReLU) comes
  out as 0, so a run that would show NaN on the CPU can show numbers on
  these GPUs. Rows without NaN are not affected. The sign of a zero from
  `sin` makes no difference to any result CyxWiz shows.
- **What to do:** when a run on a GPU looks wrong, check the data
  for missing values first (Data Studio > Profile), or run it once on the
  CPU route, which shows the NaN.
- **Status:** not worked around yet. The reproducer is in the source
  repository: `scripts/arrayfire_probes/oneapi_signed_zero`.

### oneAPI does not run on Intel UHD 630

- **Affects:** the oneAPI route on older Intel integrated graphics (UHD 630,
  8th and 9th generation Core).
- **What happens:** the oneAPI runtime fails while it activates the device,
  before any work runs. The machine's other routes are unaffected.
- **What to do:** use OpenCL, which the Engine recommends on Intel GPUs and
  which is verified on the UHD 630.

## Precision

### GPUs without float64 compute analysis in float32

- **Affects:** GPUs without double-precision support, for example Intel Iris
  Xe (OpenCL and oneAPI).
- **What happens:** classic ML, clustering, data transforms, dimensionality
  reduction and linear algebra run in float32 there instead of float64.
  Results agree with the scikit-learn and PyTorch references to float32
  precision (5e-5 relative), not to 1e-8. Iterative and chaotic methods
  agree less closely (for example t-SNE).
- **What to do:** for float64 results, choose a device that has it (NVIDIA
  CUDA or OpenCL, or the CPU route). See
  [Numerical accuracy](concepts/numerical-accuracy.md).

## Text

### Right-to-left text is joined only in the dashboard and plots

- **Affects:** Arabic (and Hebrew) text in data.
- **What happens:** the Dashboard and plots (Plot window, plot cards) draw
  Arabic with its letters joined and in right-to-left order. Other windows
  (Table Viewer, Data Studio, Properties, the Script Editor) show the Arabic
  letters one by one, unjoined and left to right. Hebrew letters have no
  font yet and show as "?".
- **What to do:** read Arabic values in a dashboard or plot; the data itself
  is unchanged.

## Python (pycyxwiz)

### An optimizer's step() from Python changes no weights

- **Affects:** pycyxwiz 0.2.0, every device.
- **What happens:** `optimizer.step(parameters, gradients)`, called with the
  dicts of `get_parameters()` and `get_gradients()` (of a layer class such
  as `Dense`, or of a `Sequential`), returns without error but updates
  nothing: the dicts hold copies. `LRWarmup.step` behaves the same.
- **What to do:** train a `Sequential` of modules and call
  `model.update_parameters(optimizer)` after `backward`, as in
  [Optimizers and training loops](python/training-loops.md). Change the
  learning rate with `optimizer.set_learning_rate`.
- **Status:** open.

### The PyCyxWiz code export's training loop does not run

- **Affects:** the **Code** button of the Studio bar with **PyCyxWiz**
  chosen.
- **What happens:** the exported `train` method and the `__main__` block
  call names pycyxwiz does not have: calling a loss object, `loss.backward()`,
  `optimizer.step()` without arguments, `loss.item()` and `device.name()`.
  Running the exported file stops at the first of them (`'pycyxwiz.Device'
  object has no attribute 'name'`).
- **What to do:** keep the exported model definition and write the loop as
  in [Optimizers and training loops](python/training-loops.md).
- **Status:** open.

## Code export

### Some exports write a model other than the graph's, without a warning

- **Affects:** the **Code** button of the Studio bar.
- **What happens:** the file is written with no message, and it describes
  another network, in these cases:
  - TensorFlow: the model's `call` leaves out **Conv2D**, **Max Pool 2D**,
    **Embedding** and **Multi-Head Attention**, and the layers after them call
    the wrong built layer.
  - TensorFlow, Keras and PyCyxWiz: **Conv2D** and **Max Pool 2D** are written
    with fixed settings (32 filters of size 3, a pool of 2; PyCyxWiz also one
    input channel) instead of the graph's.
  - TensorFlow and Keras: layers they cannot write (for example LSTM, GRU,
    Conv1D, Average Pool 2D, Reshape) are left out of the model.
  - Keras: the **Output** node becomes an extra Dense layer of 10 units with
    softmax.
  - TensorFlow, Keras and PyCyxWiz: the example training always uses Adam
    and a cross-entropy on raw scores (TensorFlow and Keras with an input
    shape of 784), whatever loss and optimizer nodes the graph has, so a
    regression or BCE graph is exported with the wrong loss. Set the loss and
    the optimizer by hand in the exported file, or export PyTorch.
  - PyTorch: in a graph with an extra Data Input (for example a separate
    validation or test set), the merges are written as a straight chain.
  - PyTorch: **Tensor Dot** and **Tensor Batch MatMul** are left out of the
    model. (**Tensor Compare** and **Tensor Logical Mask** are refused by
    name.)

  A branched graph is no longer written as a chain by TensorFlow or Keras
  (they refuse it, naming the node), and PyTorch writes **Split**.
- **What to do:** export PyTorch where you can (it writes the graph's loss
  and optimizer), and compare the exported model's layers with the graph before
  you train it. See
  [What each framework writes](concepts/model-formats.md#what-each-framework-writes).
- **Status:** open.

## Data pipeline

### Clustering and most classic model nodes learn from every row

- **Affects:** **K-Means**, **DBSCAN**, **Hierarchical Clustering**, **GMM
  Clustering**, **Linear Regression**, **Polynomial Regression**, **Naive
  Bayes**, **KNN Classifier**, **Logistic Regression**, **SVM Classifier**
  and **SVM Regressor**, placed before a Data Split.
- **What happens:** these nodes fit on every row they are given, the
  Validation and Test rows too, so the scores of those rows read better
  than new data would. Compile warns (*CW-C-0206*). The **Decision Tree**,
  **Random Forest**, **Gradient Boosting** and **Cox Model** fit on the
  Train rows and are not affected.
- **What to do:** put the node after the Data Split, or give the model and
  a model predictor separate inputs. See
  [Steps learn from the Train rows](concepts/steps-learn-from-train-rows.md).
- **Status:** open.

## Tools

### Regular expressions: ^ and $ may match at every line on Windows without Multiline

- **Affects:** Windows builds made with Visual Studio 2022 (MSVC toolset
  14.44 or older). Builds made with Visual Studio 2026 (toolset 14.50),
  macOS and Linux are not affected.
- **What happens:** in **Tools > Utilities > Regex Tester**, the **Regex
  Tester** node and `pycyxwiz.utilities`, `^` and `$` match at the start and
  end of every line even when **Multiline** is off. That compiler's regex
  library has no separate multiline mode. With Multiline on, every build
  behaves the same.
- **What to do:** to match only the start or end of the whole text, use a
  pattern that does not rely on `^` / `$` (for example check the first
  match's position), or use a Python script (`re` without `re.M`).
- **Status:** open.

## Cloud datasets and labelling

### The Cloud Browser cannot upload or download

- **Affects:** the Cloud Browser and the Dataset Manager (**Cloud
  Manager**).
- **What happens:** **Upload** is off, and there is no button that saves a
  dataset to your computer. A public dataset whose files are not in CyxCloud
  shows **Download**, which is off too. The Dataset Manager shows "No
  dataset selected": the Cloud Browser does not open a dataset in it.
- **What to do:** use the `cyxcloud` command line (`cyxcloud dataset put`
  and `cyxcloud dataset get`), see
  [Use CyxCloud](server-and-cloud/cyxcloud/use-cyxcloud.md).
- **Status:** open.

### The Annotation Editor's brush and point marks are not saved

- **Affects:** the Annotation Editor's **Brush Paint/Erase** and **Point
  Marker** tools.
- **What happens:** rectangles and polygons are saved as labels; brush
  strokes and point marks are drawn but not kept.
- **What to do:** label with **Rectangle** or **Polygon**.
- **Status:** open.

## Query Console

### A path of any length follows only one link

- **Affects:** the [Query Console](main-window/query-console.md), queries
  with `-[*]->` or `-[*1..3]->`, including the example **Find input to
  output path**.
- **What happens:** the length is read but ignored, so the pattern matches
  only two nodes joined by one link. `MATCH (a:DataInput)-[*]->(b:Output)`
  finds nothing in a graph with layers between its input and its output.
- **What to do:** write the path one link at a time, for example
  `(a)-[]->(b)-[]->(c)`.
- **Status:** open.

## Report a new issue

Open an issue with:

- the device and compute route (**Preferences > Devices**);
- the CyxWiz version (**Help > About CyxWiz...**, **Copy details**);
- what you expected and what you saw.

If you build from source, run the ArrayFire reproducers in
`scripts/arrayfire_probes/` and include their output. The full list of what
to attach is in
[Crash dumps and logs](troubleshooting/crash-dumps-and-logs.md#what-to-attach-to-a-bug-report).
