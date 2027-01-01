---
title: Check a graph with Local Debug
description: Check a selected sample or a same-split comparison batch in Studio Debugger before training.
type: how-to
area: training
audience: user
status: stable
since: 1.0.7
owner: training
last_reviewed: 2027-01-01
related:
  - layer-capture.md
  - inspect-layers.md
  - where-the-model-looks.md
  - ../graph-editor/compile-and-run.md
  - ../../main-window/toolbar.md
redirect_from: []
---

Use **Local Debug** (F6) to check how a selected sample moves through
your graph before training. A passed step means the run completed without
a blocking error. Open **Gradient health** to see which parameters
received gradients and whether the sample supports a useful check.

For a guided example, [debug a digit classifier](../../tutorials/studio-debugger.md)
and [watch tensors and pause training](../../tutorials/studio-debugger-watches.md).

## Before you start

- A graph on the CyxWiz Studio canvas with a Data Input, the model's
  layers, a loss and an optimizer. See
  [Compile and run a graph](../graph-editor/compile-and-run.md).
- Optional: the graph compiles cleanly (**Compile**, F7). Local Debug
  compiles it first anyway and stops on errors.

## Run Local Debug

1. Open the debugger: **Train > Local Debug**, **Local Debug** on the
   [Studio bar](../../main-window/toolbar.md), F6, or **View > Panels >
   Studio Debugger**.
2. In the debugger's toolbar, pick the run mode in the drop-down next to
   **Studio Debugger**. **Local Debug** is the one most graphs need; the
   other modes are in the table that follows.
3. Optional: pick the item to run with **Sample** (- / +). See
   [Which sample runs](#which-sample-runs).
4. Optional: turn on **Layer capture** to keep what every layer held. See
   [Capture what every layer holds](layer-capture.md).
5. Select **Run**. The step strip tracks progress. Each step is marked when
   it ends. **Stop** requests a stop after the current step and the debugger saves the run.
   Completed steps keep their results.
6. Read the result in the debugger's sections (next section). When Local
   Debug passed on the graph as it is now, select **Train** (F5) under the
   status line to start training.

| Mode | What it does |
| --- | --- |
| **Full Workflow** | Compiles and checks the graph once, runs supported Smoke and Local checks and inspects runtime evidence. A blocked Preflight prevents model execution. |
| **Preflight** | Checks configuration, shapes and loss. On images, optional **Data Pipeline Check** prepares one Train batch and stops before the model. Preparation can decode and cache the dataset. |
| **Local Debug** | Checks the selected item, activations, loss, gradients and optimizer on the selected device. Timings measure elapsed host time. Check the sample source for synthetic input. |
| **Smoke Run** | Uses real Train batches with a temporary model and optimizer on supported image, audio, tabular, forecast and text graphs. |
| **Runtime Trace** | Inspects existing training events, transfers, synchronizations, fallbacks and crash evidence without running the graph. |

Hover or focus a mode for help. The information icon keeps the explanation
open. **Partial coverage** means a check was unavailable or runtime evidence
was limited. Inspect the step details to see which checks ran.

### Check a few training batches

1. Choose **Smoke Run**. In **Training subset**, set **Sample target** from 1 to 128
   (default 100). The debugger uses the graph's batch size up to 32.
2. Select **Run**. The debugger reads whole batches from the Train split,
   leaving Validation and Test out. The last batch may be short or omitted
   according to **Drop last**. The **Up to** count assumes enough Train rows.
3. In **Overview**, select a step or batch. **Inspector** shows its result,
   including the input shape, host times, loss and gradients when available.
   **Open in Data** shows batch details. For supported image classifiers,
   select **All** or **Misclassified** to inspect first-batch predictions.
   **Smoke Run** and the Smoke step in **Full Workflow** save up to 32
   source thumbnails with row numbers, filenames, labels and class
   probabilities. The longest side is at most 180 pixels. Keep the local
   run folder private if those images are sensitive.
4. In **Saved runs**, find the mode and target or Preflight scope. Opening
   an earlier result restores its recorded evidence. The gallery uses
   saved pixels without reopening source paths. If the gallery is missing
   or damaged, the batch measurements remain available.

### Inspect the selected Smoke batch

The checks depend on the compiled graph. Use **Overview** to choose a
batch, then inspect the detail that applies to your graph.

| Detail | What to check |
| --- | --- |
| **Forecast windows** | Each target belongs to Train according to the prepared chronological split. Windows excluded by the split stay out. |
| **Next token** or **Token tags** | Select a position to check its actual target and whether it counts in the loss. The first 32 positions per row are retained. |
| **Paired inputs** | Compare the lengths of named parts from one source row. The speech reader validates durations against decoded audio when the graph uses supplied durations. |
| **Training objectives** | Compare each reduced loss, its weight and its contribution. All heads must have valid bindings. The debugger takes one joint backward pass and temporary update per batch. |
| **Cox risk set** | Choose an event. Rows still under observation at its time contribute, including a row censored at that time. Earlier exits do not. |

**Cox Loss** requires the complete Train cohort in one Smoke batch.
The graph's batch size and the 32-row cap both apply. A target of one
still requires every peer. If the cohort is larger, use **Train**. If
all rows are censored or no event has a peer, there is no informative
comparison. The debugger skips the update. A zero gradient in this case
cannot diagnose the model.

A run can retain filenames, token IDs, target values and source row
numbers. Treat the recording as sensitive when the training data is sensitive.

## Which sample runs

Local Debug usually runs one item forward and backward. **Sample 7** is item 7 of the dataset (row, image or clip), in
the dataset's own numbering, whichever part of the split it falls in. The
item is prepared the way validation sees it: the data steps before the Data
Split, Resize / Crop and Normalize, the label form, but no random
augmentation (flips, crops, audio noise), so the same sample gives the same
numbers every run. The stepper is locked while a run is active.

The Overview's **Sample** line names what ran and its part of the split,
for example *row 7 of blobs, test* or *image 5 of cat_dog, train*. Images,
tables in memory or on disk, sparse features and audio work this way.
For a text classifier with a tokenizer before **Data Split**, the selected
row comes from the prepared table. Local Debug uses the token width,
target column and split produced by the graph. For sequence tagging
and next-token graphs, use **Smoke Run** to inspect actual targets
and ignored positions. **Local Debug** cannot select a masked sequence.
**Full Workflow** marks that step unavailable and keeps the Smoke result.
The older dataset path can still use a synthetic sample. In that case,
the Sample line says *a synthetic sample (seed 1337)* and a warning
gives the reason. Data that a reopened project
has not loaded yet loads first, as for Train.

For **Cox Loss**, Local Debug uses the selected row and up to 31 peers
from the same split, even when layer capture is off. The debugger uses
the graph's prepared inputs. It needs real rows with verified membership.
**Training > Local debug** shows the row count, observed events and
censored rows. A batch without an event that has another row at risk
cannot support a zero-gradient diagnosis. The optimizer can still move a
weight through regularization. See the [time-to-event walkthrough](../../tutorials/studio-debugger.md#check-a-time-to-event-prediction).

A full Train batch lets Cox Loss compare all rows at risk. The compiler
still flags a batch larger than the Train split. **Smoke Run** skips
this objective because its capped batches can omit members of a risk set.

For an in-memory Arrow table connected to **Data Split**, open **Debug** on
the split node after **Local Debug**. The trace shows which part contains
the selected row. Its training, validation and test counts cover the
prepared table before class balancing. Changing **Sample** and running
again changes the row you inspect without changing the split.

For a paired speech graph with one loss, Local Debug takes a real sample
and reads the parts wired to the model and the loss. It uses each part's
recorded length to handle padding. If the named sample is unavailable,
check the dataset and target connection before running again.

## Read the run

Select a section in the row across the top. The list button on the left
shows the graph outline or recorded layers. For a completed debug run,
**Steps this run** shows each step's state. Hover a step for details.
In narrow panels, use the list and inspector buttons to switch panes.

| Section | Views | What you read there |
| --- | --- | --- |
| **Overview** | **Summary**, **Runs**, **Compare** | Review outcomes, inspect [snapshots](layer-capture.md#training-runs-and-their-snapshots), [compare saved values](../../tutorials/studio-debugger-differences.md) or [follow backward history](../../tutorials/studio-debugger-backward.md). |
| **Data** | One view | Prepared image batch or per-batch Smoke Run evidence. |
| **Model** | **Layers**, **Construction**, **Shape comparison**, **Graph path**, **Recorded tensor** | Inspect [layer values](inspect-layers.md) or follow a saved graph. **Recorded tensor** opens values from a training capture. Construction and shape comparison use the local trace. |
| **Training** | **Loss & metrics**, **Gradients**, **Local debug** | Pick an epoch on a saved training curve and inspect its captured parameter gradients. Choose **Local debug** for gradient health and the loss calculation on the selected sample or batch. |
| **Runtime** | **Execution**, **Timeline**, **Data Loader**, **Data preparation**, **Backend**, **Tensors**, **Memory**, **Crash**, **Breakpoints**, **Watches** | Check worker activity, device placement, timing, memory and crash evidence. Pause local training or scan saved outputs. |
| **Diagnostics** | **Error codes** and **Studio events** | Search messages, nodes and sources. Select a row to see details. |
| **Replay** | **Node replay**, **Sample trace** on a saved training run | Follow recorded calls or [inspect a batch and its split evidence](../../tutorials/studio-debugger-sample-trace.md). **Nodes**, **Epochs** and **Events** depend on the recording. |

The right pane follows your selection. In the debug run, **Inspector**
shows the selected trace, node or item. **Issues** and **Fixes** list
findings and recommended changes. Runtime and Diagnostics show details
for the selected event or watch.

### Identify the weights used for evaluation

Use **Runtime > Timeline > Find stalls** to inspect a retained batch,
queue waits and host timing. **Events** keeps the thread timeline.
**Capture cost** and **Startup** use separate logs. See
[Find a slow training step](../../tutorials/studio-debugger.md#find-a-slow-training-step).

Check the run ID in **Overview** and **Runtime > Execution**. A historical
trace can belong to an earlier training run. **Training** and **Validation**
give the latest measurements for each split. **Best saved** identifies
the checkpoint chosen on validation data. **Restored** confirms which
weights were loaded. **Held-out test** gives the result for the evaluated
weights and the number of samples.

- Cox Loss uses the highest available validation C-index. A batch can
  report loss before there are enough results to calculate concordance.
- For classification, read accuracy as a percentage. For regression,
  read MAE and RMSE in the target units. These runs select checkpoints
  by the lowest validation loss.
- Select a result button to inspect its event while it remains in the
  trace. Filter **Checkpoints** to distinguish resume writes from a best
  save or a restore. **Training tasks** excludes unrelated work. Use
  **Background** to inspect that work separately.
- **Event device** identifies where that event ran. If the event has no
  device information, **Run device** gives the run context when available.

In **Training > Loss & metrics** or **Replay**, expand **Run results and
checkpoint** for the saved recording. Use **Training log** to follow an
epoch. Older recordings can retain losses without a reliable metric type
or original epoch messages. See the [worked example](../../tutorials/studio-debugger.md#check-which-epoch-was-tested).

### Inspect data preparation

Open **Runtime > Data preparation** after **Local Debug** or **Full Workflow**.
Select a recorded row by number and press Enter. Use the arrows to move
within **All rows**, **Train**, **Validation**, **Test** or **Missing values**.
The selector reads saved evidence. To capture a row outside the recorded
window, set **Sample** on the debugger toolbar and run Local Debug again.

- **Rows** lists numeric model inputs. **Data Split** reports membership
  before sampling or class balancing.
- **Fill missing** compares the source and prepared table. Select a column
  for its observed replacement and the distribution of its nonempty Train
  values. A partial window describes only the recorded rows.
- **Normalize** shows the column parameters and the calculated output.
  With training statistics, Local Debug measures the Train portion even
  when the selected row belongs to Validation or Test.
- **Node Debug** opens the recorded node in the graph path. For a Local
  Debug capture, the Inspector shows its row evidence. **Open row history**
  returns to the original sample. A saved training graph may have links
  for a preparation step without a layer tensor. The graph path identifies
  that condition. Canvas navigation requires the same project and graph.
- **Materialization details** distinguishes direct input, executed steps
  and cache reuse. When the runtime trace matches this training run,
  **Data Loader** opens its requests. **Sample Trace** opens the sample
  history of a saved training recording.

To preserve training evidence, enable saved layer captures or record
backward history before starting training. Select the training recording
in **Saved runs** to inspect it after the run ends. A Local Debug or
Smoke Run ID identifies that separate check. On tabular Smoke runs
with verified row IDs, the initial selection is the first Train draw.
After Local Debug, the selection follows **Sample** again.

Row comparisons require a shared in-memory table and an unambiguous path
through a direct input or one fill step. A join, sort, unverified mapping
or unsupported source can still have stage evidence. A missing recording
does not imply that preparation failed. Existing runs without this
attachment cannot reconstruct values from the open canvas.

New local recordings keep a separate file of numeric feature values in
the run folder. Treat that folder as sensitive. Capture retains up to
2,048 rows, 128 feature columns and 8,192 cells, centered on the selected
row when possible. The file stays outside exported trace payloads.
See the [missing-value walkthrough](../../tutorials/studio-debugger.md#follow-a-missing-value-through-a-table).

## Choose a recording to compare

Open **Overview > Compare**. With no selection, choose **Inspect latest**
to open the recording shown on the card, or **Open saved runs** to pick
one. If a recording is already selected, choose **Change run**. Check the
project and time in **Inspector** before you compare.

- **This project** filters the saved recordings. **All projects** also
  includes older recordings with unknown project identity.
- For an empty list, use **Set up layer capture** before training or
  run **Local Debug**. **Retry** repeats a failed history read.
- For **Local Debug**, run a session and select an older one. The current
  session in memory provides the comparison baseline. Matching trace
  counts alone cannot establish that the results match.
- For **Training**, open **Numerical differences**. Choose a second run
  for forward outputs or parameter gradients. **Backward history** also
  lets you inspect a single recorded training batch.

## The debugger and the canvas

Under the debugger's status line:

- **Canvas** goes back to the graph. The debugger hides; F6 or **View >
  Panels > Studio Debugger** brings it back with its run.
- **Compile report** (F7) opens the compile report.
- **Train** (F5) appears once Local Debug passed on the graph as it is now,
  with the result under **Canvas Local Debug**. When you open an older
  run, **Saved session** describes that run. The canvas result still
  describes the graph you have open.

If the graph cannot run **Local Debug**, use the main toolbar's **Train**
button or F5 after reviewing the available checks. A project that requires
Local Debug before training still blocks that action. A successful **Smoke
Run** does not satisfy that requirement.

**Saved runs** (top right) reopens an earlier run from the project's run
store. **Full size** (the expand button beside it) gives the debugger the
whole width: it hides the side panels (Asset Browser, Nodes, Patterns,
Properties, Info) while the debugger is shown. Select it again, switch to
another tab or close the debugger, and the panels come back.

To ask about one node, right-click it on the canvas and choose **Explain in
Studio Debugger**. The debugger opens, runs **Preflight** on the graph (your
chosen mode stays as it was) and then shows what it found for that node.
While another debugger run is active the item only opens the debugger.

## Debugger options

The live training status updates to the final result when training ends,
including early stopping. It then becomes historical training evidence.
Selecting a saved debugger run keeps that run's evidence; later training
does not replace it.

The **Settings** button at the right of the debugger's toolbar
opens:

| Group | Option | What it does |
| --- | --- | --- |
| DATA | **Rebuild prepared data on the next run** | The next run prepares the dataset again (TF-IDF, encoders, ...) instead of reusing the copy it shares with Train. Applies to one run. |
| VIEW | **Show trace timeline** | Shows or hides the trace timeline under the run. |
| VIEW | **Wide inspector** | Widens the inspector on the right. |
| VIEW | **Inspector width (px)** and **Trace height (px)** | Set preferred pane sizes. The available space limits the actual size. |
| VIEW | **Reset pane sizes** | Puts the inspector and the timeline back to their first sizes and hides the timeline. |
| TRACE CAPTURE | **Persist training trace to disk** | Writes the training trace to disk while training runs, so a crash leaves evidence. |
| TRACE CAPTURE | **Write every N events** | How often it writes (at least 1). These routine writes are made beside training, so they do not slow its steps; a warning, a failure, a checkpoint and the run's start and end are written at once. Lower gives better crash evidence; higher writes less. |
| TRACE CAPTURE | **Keep recent events** | Sets the limit for each history, from 20 to 5,000 events. Lowering it immediately trims both recent events and retained node events. |
| SESSION | **Clear current session** | Clears the run shown in the debugger. Greyed while a run is active. |

## If something goes wrong

- **Run is disabled, "The graph editor is not available"**: no graph is
  open on the canvas. Open or create one.
- **Smoke Run** can be unavailable when a split, mask, target or paired
  source cannot be verified. Check **Preflight** and the graph's bindings.
  Preference pairs need a reference model and a full training run.
- **The Sample line says "a synthetic sample"**: the data cannot hand over
  one item by number (token tagging, the older dataset path). The run still
  checks shapes and gradients, on generated values.

## Related

- [Capture what every layer holds](layer-capture.md)
- [Inspect the layers](inspect-layers.md)
- [See where the model looks](where-the-model-looks.md)
- [Compile and run a graph](../graph-editor/compile-and-run.md)
- [Training](index.md)
