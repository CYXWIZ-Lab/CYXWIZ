---
title: The Studio bar
description: Every button, menu and status chip on the bar above the CyxWiz Studio canvas, and how the bar folds when narrow.
type: reference
area: general
audience: user
status: stable
since: 1.0.7
owner: main-window
last_reviewed: 2026-12-23
related:
  - index.md
  - ../user-guide/graph-editor/compile-and-run.md
  - ../user-guide/graph-editor/canvas.md
  - ../user-guide/training/studio-debugger.md
redirect_from:
  - ../usage/studio_toolbar.md
---

The Studio bar is the toolbar at the top of the CyxWiz Studio canvas. It
is one row:

> the graph · Save · Edit · View · the mode · the framework · Code · More ...
> Compile › Local Debug › Train

The Studio's tab names the graph, for example **CyxWiz Studio ·
mnist_mlp** (**Untitled** when the graph has no file), with a dot after the
name while it has unsaved changes. A window of its own shows the same
title.

## The graph

**The graph's button** shows the file name (or *Untitled graph*) and a dot
when the graph changed since it was saved. Hover for the file path, or "Not
saved to a file yet". Click it for the graph menu:

| Item | What it does |
| --- | --- |
| **Save** (Ctrl+S) | Writes the graph's file. A graph with no file asks for a name. On an empty canvas it writes nothing and says *Nothing to save yet*: "The canvas is empty. Add a node, then save." |
| **Save As...** (Ctrl+Shift+S) | Writes a new file; the open graph moves to it |
| **Load...** | Opens another graph in place of this one. The loaded graph starts its own undo history: Ctrl+Z does not bring back the previous graph, so a graph with unsaved changes asks **Save changes to (graph)?** first (see [Save the graph](../user-guide/graph-editor/canvas.md#save-the-graph)) |
| **Export a copy of the graph...** | Writes a copy where you choose; the open graph stays on its own file |
| **Make a Python node...** | Opens the Python node maker |
| **Clear the canvas...** | Asks **Clear the canvas?** with the number of nodes and links, then removes them. Ctrl+Z brings them back. The file changes only when you save |

While a run keeps the graph busy (training, a test, a pipeline, a Data
Input loading its data), **Load...** and **Clear the canvas...** are greyed
out with the reason ("Not while ...").

**Save** is also a button on the bar. Ctrl+S and Ctrl+Shift+S save the
graph while the canvas has the focus; in the Script Editor they save the
script.

A starter graph, a pattern and an imported model open as *Untitled
graph*, so Save asks for a name and never overwrites the example files.

## Edit and View

- **Edit**: **Select all** (Ctrl+A), **Duplicate** (Ctrl+D), **Delete
  selected** (Delete). With nothing selected, Duplicate and Delete are
  greyed out with "Select nodes first".
- **View · 100%** (the current zoom on the button): **Zoom** **-** and
  **+** (from 25% to 200%; the view keeps its centre), **Zoom to 100%**,
  **Fit all nodes** (F), **Minimap** (M), **Find in the graph** (Ctrl+F).

See [The canvas](../user-guide/graph-editor/canvas.md) for moving around,
selecting and undo.

## The mode, the framework and Code

The mode decides how **Train** and **Code** treat the graph. Hover each for
what it does:

| Mode | Use it to |
| --- | --- |
| **Code Gen** | Turn the graph into Python code for a framework |
| **Data Pipeline** | Run the data steps only (**Execute Pipeline**); training nodes run in Train |
| **Local Training** | Train the whole graph on this computer |

- **The framework** (only in **Code Gen** mode): **PyTorch**,
  **TensorFlow**, **Keras** or **PyCyxWiz**. In the other modes the Code
  menu names the framework it uses, so code is never written for a
  framework you cannot see.
- **Code**:
  - **Generate <framework> Code into Script Editor** opens a Script Editor
    tab named after the graph and the framework (`mnist_mlp_pytorch.py`). A
    second Generate replaces that tab's text.
  - **Save <framework> Code as .py...** asks where, then writes the file.
  - When the graph cannot become code, both are greyed out with the reason
    ("The canvas is empty. Add a node first.", "Graph must have at least
    one Output node.").
  - If the exporter detects an unsupported layer, **Generate** and **Save**
    report the reason on the canvas before opening an editor or file picker.
    For example, a Conv3D graph can train in Studio even when Python export
    is unavailable. TensorFlow and Keras write
    a straight chain of layers only, so they refuse a graph that branches (a
    Split, a merge such as Add or Concatenate, or a layer two layers read)
    and name the node where it branches: export it to PyTorch. PyTorch
    writes branches, merges and Split in a graph with one Data Input (see
    [Split and merge branches](../user-guide/graph-editor/branched-graphs.md#export-a-branched-graph)).
  - A pool is written as the Engine sizes it: a Max or Avg Pool's stride is
    its window when not set, and a Global Avg or Max Pool is one value per
    channel on a feature map, or the mean or maximum over time on a
    sequence.
  - PyTorch and PyCyxWiz code take a layer's input width from the graph: a
    recurrent layer, or a LayerNorm set to `AUTO`, reads the width of what
    feeds it (an Embedding, Dense, recurrent, attention or transformer
    layer, through Dropout, activations and normalization, or a Data Input
    or Reshape shape of rows or steps). When the data sets that width (a
    time-series window, for example), PyTorch's LayerNorm is a
    `LazyLayerNorm` that reads it on the first forward pass, as
    `nn.LazyLinear` does for Dense. PyCyxWiz has no lazy LayerNorm and stops
    with that reason. A recurrent layer then uses its own `input_size`, or
    512, so set `input_size` to the number of features.
  - In Studio, the Script Editor and Console use the device selected in
    **Preferences > Devices** when the next run starts. Generated PyCyxWiz
    models keep the active device even if the launcher set `AF_BACKEND`
    or `CYXWIZ_DEVICE_INDEX`.
    If the saved device cannot be resolved, check the device in Preferences
    before retrying. Recreate models after changing devices so their weights
    are allocated on the selected device.
  - To run a generated PyCyxWiz script on a specific device in a fresh
    Python process, set both `AF_BACKEND` and `CYXWIZ_DEVICE_INDEX`.
    For example, `AF_BACKEND=opencl` and `CYXWIZ_DEVICE_INDEX=1`
    request the second device listed by ArrayFire's OpenCL backend.
    Indices depend on the machine and backend. An index without a backend,
    an invalid index or a device that fails verification stops model creation.
  - Without an explicit index, standalone PyCyxWiz models keep the active device
    when `AF_BACKEND` is unset or matches the selected backend. For example,
    after selecting OpenCL device 1 with
    `cx.Device(cx.DeviceType.OPENCL, 1).activate_exact(True)`, check the
    result before creating the model. A different explicit `AF_BACKEND`
    requests that backend's default device. If verification fails, model
    creation stops. A Dense layer uses the graph's input width when known
    and otherwise initializes once from the first batch.
  - A line under the bar says what was written where, for example
    "Generated 118 lines of PyTorch code into Script Editor tab
    mnist_mlp_pytorch.py · 14:32". **Hide** removes it.
- **Execute Pipeline** (in **Data Pipeline** mode) runs the data steps.
  While it runs, the bar shows its progress and **Cancel**.
- A graph with simulation nodes shows **Run Sim** instead, and during a run
  **Pause** (or **Resume**), **Step**, **Stop Sim** and the simulation time.
  See [Graph simulation](../user-guide/simulation/graph-simulation.md).

### Train a dense model from a numeric CSV and reuse its predictions

For a CSV with a header and a named label, connect **Data Input → Data Split
→ Data Loader → Dense**. Connect the loader's labels to the loss separately.
The runnable export supports a row split, optional **Normalize** after the
loader, ReLU, Tanh, Sigmoid and Dropout between dense layers, and either
integer class IDs with cross entropy or one numeric target with MSE, L1,
Smooth L1 or Huber loss. Use mean reduction and one Adam or SGD update per
batch, a constant learning rate, zero weight decay and no gradient clipping.
SGD supports momentum and Nesterov.

The reader leaves out **ID**, **Group**, **Weight** and **Ignore** columns
before converting feature values to numbers. Rows have equal weight, even
when a Weight column is present. The named label stays the target regardless
of its assigned role. For prediction, supply only the remaining feature
columns in their original order. Validation and test output report MAE for
L1, MSE for the other regression losses and accuracy for classification.

The script needs NumPy and the selected framework in the
[project environment](../user-guide/scripting/python-environment.md#install-packages).
If NumPy is missing, open **Console → + → Commands**, run `pip install numpy`
and wait for it to finish.

In the Script Editor, **Run** reads the CSV path from the generated settings.
Choose a file on **Data Input** before generating the script. Studio ignores
command-line arguments left by earlier scripts.

The generated program trains new weights. To keep them for inference, pass
a new filename when you run the saved script. For example, with a PyTorch
export named `graph_pytorch.py`, run
`python graph_pytorch.py rows.csv --save-inference fitted.npz`.
Omit `rows.csv` to use the graph's source path.

In a later Python session, import the same script and pass **raw** feature
rows in training order. Replace these example names with your CSV headers
and leave out the label.

```python
from graph_pytorch import load_inference

model = load_inference("fitted.npz")
output = model.predict([[1, 7], [2, 7]], columns=["feature", "constant"])
```

The file keeps the weights, column order and normalization fitted during
training. The prediction returns class scores or a scalar per row. Supply
column names to check their order. Use a Studio training checkpoint to
resume training with optimizer state. The inference file is specific to
the exported graph and framework.

### Train PyCyxWiz on prepared sequence batches

Use **Data Input** with sample shape `[steps, features]` and connect a single
chain ending in **Adam**. The following layouts accept one target per sequence.

- **RNN**, **GRU** or **LSTM** with **Return sequences** off → **Dense** →
  **MSE** or **Cross Entropy**. A bidirectional layer joins the final forward
  state with the final reverse state for each row.
- **Attentive Pool** → optional **Dense** embedding → **Cosine Dense** →
  **Angular Margin Loss**. An optional recurrent layer before the pool must
  return every step. Use the class count from loaded training data or select
  **Typed** on Cosine Dense.

Supply prepared features and targets from Python. The exported model accepts
right-padded input and a list of real step counts. Each count must be between
one and the padded width. For example, after generating a three-class speaker
model with three input features, run this in the same Python session.

```python
import numpy as np
import pycyxwiz as cx

model = GeneratedModel()
frames = np.random.default_rng(60).normal(size=(3, 5, 3)).astype(np.float32)
x = cx.Tensor.from_numpy(frames)
y = cx.Tensor.from_numpy(np.array([1, 2, 0], dtype=np.int32))
lengths = [5, 3, 1]
model.train(lambda epoch: [(x, y, lengths)], epochs=3)
scores = model.predict(x, lengths).to_numpy()
```

The batch function receives the epoch number starting at one. It can read
and yield successive batches from your own loader. The angular margin grows
according to the saved epoch setting. For MSE use floating-point targets
shaped `[batch, output_width]`. The recipe uses mean loss, constant Adam
settings, no gradient clipping and zero weight decay. Other recurrent exports
marked **Forward only** require Studio for training.

### Train from audio files

Use one audio **Data Input** with a sequence classifier. Feed waveforms
directly or place **Spectrogram**, **Mel Spectrogram** or **MFCC** before the
model. Choose **Whole** to read each recording in full. Set a positive
maximum duration for **Head**, **Centre** or **Random**. Random uses a new
window each training epoch and the centre window for fitting statistics,
validation, testing and prediction.

Pass paths and integer class IDs in manifest order. If you skip unusable
rows, supply the remaining original indices as `row_ids` so random windows
and augmentation still match the manifest. Keep the same class map
for evaluation. The script returns a partition ID per
recording (0 train, 1 validation, 2 test). For a group column, also pass
`groups=group_ids` using the manifest's integer IDs. Each negative ID denotes
an ungrouped recording. With no **Data Split**, the default shares are
80% training, 10% validation and 10% test. If you already separated your
training rows, omit the split node and use `pre_split=True` to train on all
supplied rows. With no loader the default is ten epochs of 32 clips per batch.

```python
model = GeneratedModel()
parts = model.train_audio(paths, class_ids)
print(model.audio_metrics)
model.save_audio("speaker.cyxmodel")
restored = GeneratedModel()
restored.load_trained_audio("speaker.cyxmodel")
scores = restored.predict_audio(new_paths[:16]).to_numpy()
```

Keep the weights and `.audio.json` file together. **Normalize** can use a
fixed mean and standard deviation, per-clip statistics or per-bin statistics
fitted on clean training frames alone. The split seed controls membership.
The **Data Loader** seed controls epoch order, random windows and augmentation.
Override loader settings with `batch_size`, `epochs`, `shuffle` or `seed`
in `train_audio`.

`model.load_audio(paths)` returns one clean batch and its valid lengths.
To reproduce a training batch, pass `phase="train"`, the one-based `epoch`
and original `row_ids`. Decoding and channel averaging run on the CPU.
ArrayFire handles resampling, gain, room echo, recorded and generated noise,
feature extraction, normalization and feature masks. Short clips get the minimum samples for one
frame. Right padding stays zero. If augmentation applies to all parts,
validation and test reuse fixed draws. Prediction always stays clean.

For direct SDK use, call `cx.AudioProcessing.load_batch(paths, 16000,
feature="mel", n_fft=400, hop_length=160, n_mels=40, scale="log")`.
#### Reuse decoded clips

For repeated crops, pass the same optional host cache to the SDK or to a
generated model. For example, after setting up any required recording pins,

```python
cache = cx.AudioClipCache(max_bytes=32 * 1024 * 1024)
parts = model.train_audio(paths, class_ids, clip_cache=cache)
scores = model.predict_audio(paths, clip_cache=cache)
cache.clear()
```

The same argument works with `model.load_audio` and
`cx.AudioProcessing.load_batch`. The cache keeps original mono samples at
their source rate. Each request still applies its own crop, resampling,
augmentation and normalization. Model weights and saved graphs exclude
cached samples. Omit the argument for one-off reads.

The default cache budget is 32 MiB. `cache.bytes_used` reports retained
sample buffers. Metadata, temporary decoded clips and active batches have
separate costs. For MP3, Vorbis and Opus files larger than the budget,
the cache can keep multiple recent source windows and a verified frame
count. All files share the same byte budget and 4,096-entry limit. A
window larger than the budget and oversized WAV or FLAC clips are read
without retention. Clear the cache after replacing files, especially
when an edit preserves both file size and modification time.

For a large, seekable Ogg Vorbis file, builds with OpenSSL can record
a checksum for each 4,096 source frames during the first full decode.
On a later single-window miss the reader checks every block it seeks to,
including both edges. A mismatch triggers a fresh sequential read.
The checksums are shared between windows and released with them. Each
index is limited to 1 MiB and one sixteenth of the cache budget. Total
retained checksum storage is at most a quarter of retained sample bytes.

When a batch requests centre or random crops from the same compressed
path, the loader collects missing windows in source order and returns
them in the original row order. The first read verifies the recording.
An inaccurate duration can require a second pass. A new offset outside
the cache may still require decoding from the beginning to preserve
codec history. No decoder stays open between calls.

Use `cx.AudioProcessing.read_audio_header(path)` for a quick inspection.
Header frame counts can be approximate or unknown. Use
`cx.AudioProcessing.check_audio(path)` for a verified count. To match a
full decode, uncached MP3 and Ogg windows decode and discard the prefix in
bounded blocks. Later crops of a long compressed recording can take longer.

On Windows, CyxWiz keeps compiled ArrayFire kernels across launches when
ArrayFire would otherwise use its default temporary directory. CUDA uses
`%LOCALAPPDATA%\CyxWiz\Cache\ArrayFire`. OpenCL uses the `OpenCL`
subfolder, with separate entries for each device. Explicit ArrayFire cache
settings, including `AF_JIT_KERNEL_CACHE_DIRECTORY`, take precedence.

The first batch can take longer when a device needs to compile new kernels.
Later launches can reuse matching entries even if the temporary directory
changes. This cache holds compiled kernels separately from audio clips.

#### Add noise recordings and room responses

Connect a separate audio **Data Input** to each active **Noise** or **Rooms**
pin. Give the generated model the corresponding lists of usable files in
manifest order before training. Keep those files separate from the main
dataset, including validation and test clips.

```python
model = GeneratedModel()
model.set_recordings(noise_paths=noise_files, room_paths=impulse_response_files)
parts = model.train_audio(paths, class_ids)
```

Omit the argument for any unused pin. **Made** rooms need no impulse
recordings. Keep the files available when preparing a new training run.
Prediction and loading a trained model for inference need only the saved
weights and preprocessing settings. Call `set_recordings` again after
changing devices.

By default, `storage="device"` decodes each bank once and keeps it on the
selected device. For a larger collection, use
`model.set_recordings(noise_paths=noise_files, storage="stream")` and
include `room_paths` if that pin is active. Streaming reads only the chosen
noise windows and room responses during training. It trades extra file reads
and transfers for lower device memory use. Keep the original files unchanged
and accessible throughout the run. Some compressed files need a full scan
to determine their length when you attach the bank.

For direct SDK use, pass a `cx.AudioRecordings(paths, sample_rate)` object as
`noise_bank` to `load_batch` and set `recorded_noise_probability`. Use
`rooms=True` when constructing a `room_bank` and set `room_probability`.
Choose `rooms="made"` with `room_probability` to synthesize responses.
A room impulse may have at most 1,048,576 samples after resampling.
Both SDK banks accept `storage="stream"` independently. The limit of
1,073,741,824 resampled samples applies to a whole device bank or to each
streamed file. Batch data, temporary arrays and selected windows still need
to fit on the active device.

#### Extend the feature vector

Set `preemphasis` between 0 and 1. For Spectrogram and Mel Spectrogram,
`scale="pcen"` uses per-channel energy normalization. MFCC requires a log
or dB scale. Set `deltas="delta"` or `"delta_delta"` to append first or
first and second differences. Use an odd `delta_win_length` from 3 to 99.
The optional `rms`, `zero_crossings`, `spectral_centroid`,
`spectral_bandwidth` and `spectral_rolloff` values follow those blocks
in that order. A frequency mask repeats on each block and leaves those
extra measurements intact. A time mask covers the entire frame.

Use Studio for whole-class splits and for training on externally supplied
validation or test datasets.

### Train a recurrent token classifier

For prepared `[batch, steps, features]` inputs, enable **Return sequences**
on the recurrent layer. Connect **TimeDistributed Dense** with untied weights,
**Cross Entropy** and **Adam**. Supply Int32 `[batch, steps]` class IDs
and a valid length for each right-padded row. Call
`model.train_batch(x, token_ids, lengths)`. The script replaces padded
positions with the loss's ignore index and excludes any real positions
already marked with that value. Predictions retain every step. Use the
lengths to discard padding when interpreting the scores.

## Compile, Local Debug and Train

The right side of the bar holds the three steps from a graph to a trained
model. **Compile** and **Local Debug** each have a name (click to run the
step) and a chip with their last result (click for its menu).

| Step | Key | Click the name | The chip |
| --- | --- | --- | --- |
| **Compile** | F7 | Checks the graph and opens the compile report | **Empty**, **Not checked**, **Checking...**, **Ready**, **N errors**, **Failed**. Menu: **Open the compile report**, **Show the first finding on the canvas** |
| **Local Debug** | F6 | Runs one forward and backward pass in the Studio Debugger | **Not run**, **Running...**, **Passed <time>**, **Failed**, **Graph changed**. Menu: **Run Local Debug**, **Open the Studio Debugger** |
| **Train** | F5 | Starts training | No chip; while training, the run's line takes its place |

- Compile checks the graph as you edit (shortly after each change). In
  **Data Pipeline** mode it does not (a data graph has no model): the chip
  says **Not checked** until you press Compile.
- Local Debug says **Graph changed** when it ran on the graph before your
  last edit (an **Apply** on a Data Input counts). Only one Local Debug runs
  at a time.
- **Train** is greyed out, with the reason on hover, when it cannot start:
  "Training is not available yet (no dataset loaded?)", "The graph is not
  ready to train. It needs a dataset input, model layers and a loss.",
  "Train waits while a Data Input is loading its data. It can start when
  that ends.", or, when the project requires it, "This project requires a
  passing Local Debug (F6) on this graph".
- While training, Train's place shows **Epoch 3 / 10** with **Pause** (or
  **Resume**: "Paused at epoch 3 / 10") and **Stop**. A run waiting for the
  GPU says **Waiting for the GPU** and shows no **Pause**: it has not
  started, so there is nothing to pause (a run paused before its wait keeps
  **Resume**). **Stop** pressed while the run is still starting (its data
  being read, its model being built) ends it before the first epoch, as
  cancelled. The arrow beside **Stop** holds **Stop** and **Stop and keep a
  checkpoint**: the second saves a resume checkpoint at the batch the run is
  on, then stops (after an epoch's last batch it keeps the whole epoch; the
  resumed run validates it). It works for every kind of data: tables in
  memory or on disk, text, series, images, audio and sparse features. A
  plain **Stop** keeps only the checkpoint of the last finished epoch. The
  same choice is in the **Train** menu and the Training Dashboard's **More**
  menu. With the Data Loader's **Keep resume checkpoints** at 0 the run keeps
  none, and the choice is greyed with that reason. **Train > Resume a run...**
  continues a stopped run (see [Continue a stopped
  run](../user-guide/training/checkpoints-and-early-stopping.md#continue-a-stopped-run)).
  A reinforcement-learning (PPO) graph shows its update and steps the same
  way.

What Compile checks, what each run mode does, and what Train does with
your data before it trains:
[Compile and run](../user-guide/graph-editor/compile-and-run.md#what-train-does-first). Local
Debug in depth: [The Studio Debugger](../user-guide/training/studio-debugger.md).

## An empty canvas

An empty canvas says **Start a graph**, with three buttons:

- **Search nodes**: the search box at the top right of the canvas takes the
  keyboard;
- **Open the Nodes panel**: drag a node from it onto the canvas;
- **Open an example graph**: one of the five task starters of the
  [start page](start-page.md#task-starter-graphs), opened as *Untitled
  graph*.

## Find in the graph

Ctrl+F (or **View > Find in the graph** on the bar) opens a find bar in the
canvas's top-left corner. It finds nodes by name, by type, and by any
setting's name or value ("dense", "relu", "0.001").

- Every match gets a ring; the current one is stronger and the view
  centres on it.
- **Enter** or **F3** goes to the next match, **Shift+Enter** or
  **Shift+F3** to the previous one; **Esc** closes the bar.
- "2 of 3" says where you are; "No match" when nothing matches.

## A narrow canvas

Nothing is cut off. When the row is too narrow it folds, in this order, and
unfolds as it widens:

1. The mode becomes a menu, **View** drops the zoom from its button, and
   the simulation buttons keep their icons only.
2. One at a time, into **More** at the end of the left side: Local Debug,
   Compile, View, Edit, Code (with Execute Pipeline), the framework, Save.
3. A run's line shortens to its state (*Epoch 3 / 10*, *Paused 3 / 10*,
   *Waiting*); hover it for the whole line.
4. The mode goes into **More**, and last the graph's button keeps only its
   icon and the unsaved dot.

**Train** (or a run's line) and a running pipeline's progress always stay
on the bar. In the default layout the Studio is this narrow: the graph's
button, **More** and **Train**. While Compile is in **More**, a dot on
**More** keeps its state in sight: green when the graph compiles, red when
it does not, grey before the first check. Hover **More** for the line
("Compile: Not ready to train: 2 errors").

## The canvas footer

Along the bottom of the canvas: the node and link counts, the selection
("2 selected"), frozen layer totals, and the mode ("Data Pipeline mode ·
training nodes run in Train"). While a run would refuse a load or clear, it
says "Graph replacement locked: ..." with the reason.

## Related

- [Graph editor](../user-guide/graph-editor/index.md)
- [Keyboard shortcuts](../reference/shortcuts.md)
