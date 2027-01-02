---
title: Capture what every layer holds
description: Turn on layer capture in the Studio Debugger to keep each layer's activations, weights and gradients from Local Debug and training runs.
type: how-to
area: training
audience: user
status: experimental
since: 1.0.8
owner: training
last_reviewed: 2026-12-28
related:
  - studio-debugger.md
  - inspect-layers.md
  - where-the-model-looks.md
---

Local Debug and training can keep what every layer held: its input and
output, its weights (with BatchNorm's running statistics as kept state) and
the gradients of the weights. The layer views of the Studio Debugger read
these captures. Capture is off until you turn it on.

## Turn on layer capture

1. In the Studio Debugger's toolbar, select **Layer capture**. The button
   names what the next runs keep, for example *Layer capture: every 5
   epochs*.
2. Under **Next run**, choose **When**, **What to keep** and **Evaluate on**.
   In a narrow panel, expand **Next run** first.
3. Check **Plan**. Select a layer under **Layer coverage** to see its
   inputs, outputs and model tensors in **Inspector**. The star beside a
   layer gives its first output priority. Star individual tensors in the
   inspector to choose a different output, input, weight or gradient.
4. Review **Storage & retention** before reducing the run count. Close
   the panel and start **Local Debug** (F6) or **Train** (F5). Changes
   during a run take effect on the next launch.

| Setting | Effect |
| --- | --- |
| **Off** | Skip evaluation snapshots. **Record backward history** is independent. |
| **Local Debug** | Keep one snapshot from each Local Debug pass. |
| **Training** | Also capture every **N** epochs (initially 5) and at the final completed epoch, even after early stopping. |
| **What to keep** | Choose activations, parameters including kept state, or parameter gradients in any combination. A training graph with multiple losses can capture activations and parameters. Its evaluation gradients are unavailable. |
| **Evaluate on** | **Picked sample** or **Batch of 8** starting with the selected item. |
| **Snapshot limit (KiB)** | From 1 to 262,144 KiB (256 MiB) of tensor data per evaluation. The initial limit is 256 MiB. |
| **Keep last N runs** | Keep snapshots for the newest verified runs in this project. The initial count is 10. |

Expand **Session defaults** to **Save as my default** or **Use my defaults**.
You can also edit the defaults in **Preferences > Studio Debugger**.
Priorities stay in the current session and apply only to the matching
project and graph revision. The automatic data load at launch preserves
the stars while filling in dataset metadata. Editing the graph or changing
projects invalidates them. Stars never arm live watches.

### Read the plan

The plan counts a tensor at each call and port. An output and the input
that receives it both count. Sample count multiplies activation sizes.
Weights, state and parameter gradients count once per captured module.
A star gives the tensor first access to the budget. When several stars
compete, capture order decides which fit. Changing the order of your
clicks has no effect.

- **Confirmed** means the estimated whole tensor fits.
- **Pending** means its size or an earlier allocation is unresolved.
  The displayed total counts only confirmed tensors.
- **Over budget** means the whole tensor would be skipped. Raise the
  limit, reduce the sample count or clear other priorities.

For losses that compare rows, Local Debug can use up to 32 items from
the same split. The Local Debug plan shows that maximum. In **Training**
the plan uses the selected sample setting. Check **Recorded samples**
to see how many items actually ran.

The actual pass decides what is saved. Shapes, optional paths and
available gradients may differ from the compiled plan. The scheduled
total assumes all planned epochs run. It excludes file metadata,
backward history and peak device memory.

**Preferences > Studio Debugger > Layer views** also holds the defaults for
feature-map colour and order, the Where it looks method, Top images,
Embedding and Unit weights. See [Inspect the layers](inspect-layers.md)
and [See where the model looks](where-the-model-looks.md).

## What a training snapshot is

A training snapshot runs the sample forward and, when gradients are requested,
backward. It runs with no
weight update and with the model in evaluation mode (BatchNorm on its
running statistics, no dropout). Training therefore comes out exactly the
same with capture on or off. The snapshot's gradients are those of that
evaluation pass, not of a training batch.

When a numbered batch would run past the end of the dataset, the snapshot
uses the picked item alone. If a requested item within the dataset cannot
be read, the Engine logs the reason and disables snapshots for that run.
Training can continue. Local Debug also reports the read error.

## Where captures are kept

Snapshots live under `debug_runs/studio/<run>/layers/`. Local Debug
uses `local_debug` and training uses names such as `epoch_0005`.
**Storage & retention** previews the effect of one new run. Its count
includes that new run. After a successful save the Engine may remove
older snapshot files. It protects loaded captures, other projects and
older folders whose ownership it cannot verify. Training records,
preparation, validation and backward history stay available. Reducing
the count alone does not delete anything.

Open a recorded snapshot, then choose **Layer capture > Performance**.
**Recorded tensor payload** counts each retained tensor at each call and
port. **Snapshot files** measures the space the snapshot uses on disk.
When several inputs receive the same recorded output, the Engine can
save that output once. Each input keeps its own name and pin. If the
output was omitted, a retained input still gets its own file.

Evaluation and collection measure the extra model pass during training.
Readback and tensor files include moving the tensors from the device and
writing their files. Device work can finish during readback. The final
index write falls outside that timer. Local Debug already runs the model,
so it has no separate evaluation time. Older recordings may lack timers.

To measure total overhead, warm up both paths, then time matching runs
with capture off and on through the last save. Keep the graph, device,
seed, data order, steps and backward history identical. Epoch timing
alone ends too early to measure this cost.

The Engine updates `training.json` beside the snapshots at each recorded
epoch and again when training finishes. It keeps the points between
snapshots in memory until the next save. Each save includes the whole
curve so far, the graph name and the sample names, labels and classes.
The curve uses the model's metric, including C-index for time-to-event
models, and includes validation results when available.

## Training runs and their snapshots

**Overview > Runs** lists the saved runs, newest first: Local Debug runs and
training runs that kept layer snapshots. A training run's line names its
graph, its epochs, its best validation (and at which epoch) and its snapshot
epochs, for example *20 epochs · best validation 92.97 % (epoch 18) · 4
layer snapshots (epochs 5, 10, 15, 20)*. A Local Debug run's line says
whether it passed and its issues; **Details** gives its traces, events,
graph, device, transfers and where it is saved. Click a run to show it.

**Overview > Compare**, for a shown training run, is its snapshot table:
each snapshot's epoch, training loss, validation loss, validation accuracy
(or MAE) and size on disk, with **Open in Model > Layers**. For a Local
Debug run, Compare sets the run against the latest one.

## Follow a recorded computation

1. In **Overview > Runs**, choose a training run that kept snapshots.
2. In **Training > Loss & metrics**, select an epoch on the curve. The curve
   can include epochs without a snapshot. Choose a recorded epoch to see tensors.
3. In **Model > Layers**, select a call. A split can have several outputs
   and a merge can have several inputs. Check the pin order when you
   compare each output with the next input. A capture size limit can
   leave individual values unavailable.
4. In **Model > Graph path**, follow the connections saved with the run.
   A node can appear on the graph without a recorded computation.
5. In **Training > Gradients**, select a parameter gradient to inspect its
   recorded values. For a single sample run, choose **Training > Local debug**.

A block such as the Cyx Transformer Decoder keeps the input and final
output of the block. Its internal repeats share weights and appear as one
call. A parameter-free operation can have activations without weights or
parameter gradients.

## Limits

- Paired speech captures use the named sample and its lengths. Local Debug
  supports one loss. Training snapshots with multiple losses omit gradients.

- Data that cannot hand over an item by number (token tagging sequences,
  sparse features in training) has no training snapshots; the log says
  why.
- Snapshots saved before the epochs were kept show *not recorded* in
  Compare.

## Related

- [Check a graph with Local Debug](studio-debugger.md)
- [Inspect the layers](inspect-layers.md)
- [See where the model looks](where-the-model-looks.md)
- [Training](index.md)
