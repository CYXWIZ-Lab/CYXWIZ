---
title: Find the first numerical difference between training runs
description: Compare saved outputs and parameter gradients, check which tensors were paired and inspect the first value outside tolerance.
type: tutorial
area: training
audience: user
status: experimental
since: 1.0.8
owner: training
last_reviewed: 2026-12-21
related:
  - studio-debugger.md
  - studio-debugger-watches.md
  - ../user-guide/training/studio-debugger.md
  - ../user-guide/training/layer-capture.md
---

Two training runs can finish with the same accuracy even when intermediate
values differ. Compare the outputs and parameter gradients for the same
evaluation batch to locate the first **recorded** difference outside tolerance.

Allow about 10 minutes after [debugging the digit classifier](studio-debugger.md).
Use the same project copy. A CPU is enough.

## 1. Record a repeat

1. Keep the first run and its checkpoints. In **Studio Debugger > Settings**,
   keep [layer capture](../user-guide/training/layer-capture.md) enabled during
   training. Select **Activations** and **Gradients**, save every epoch
   and keep room for at least two runs.
2. Start a fresh local training run with the same graph, split, seeds and
   device. Wait for the dashboard to show completion.
3. In **Studio Debugger**, click **Saved runs** to refresh **Overview > Runs**.
   Check that both **Training** entries have three snapshots for the
   three-epoch example. Choose **Compare** on the earlier entry.
4. Switch from **Snapshots** to **Numerical differences > Forward outputs**. Check the run
   IDs. The selected recording starts in **A**. Choose the repeat in
   **B** and press **Compare**. To remove the second recording, open
   **B** and choose **Clear selection**.

## 2. Check what lined up

Open **Run alignment**. Check the graph, evaluation batch, data and split,
initialization, training plan, environment and resume cursor. A matched
seed tells you how the run started. It cannot prove the initial weights
were identical.

If the comparison is blocked, read the reason before picking another run.
For example, freezing a Dense layer changes the saved graph. Changing the
device can change which provider executed an operation. Raising a tolerance
cannot resolve either mismatch.

A missing checkpoint may still leave both sets of saved values available
for inspection. **Partial evidence** means some alignment information or
values are missing. A gap represents an unavailable comparison. Later calls
keep their original identities.

## 3. Find a value

Choose **Hide alignment**. Read the total number of values compared, the number
outside tolerance and any gaps. With matching repeats you may see zero
differences. Select the last epoch and **Cyx Attention** in **Forward calls**,
then click a point on the plot. Check that A and B agree at that offset.

![Two CUDA recordings with Cyx Attention selected at epoch 3, matching values at offset 17 and zero gaps](images/studio-debugger-differences-1.0.8.jpg)

In this example, all 9,456 recorded values are within tolerance. Both runs
show about −2.23341 at offset 17. The two lines overlap at this point.
Your values can differ.

If you have differences, choose **First difference**. The debugger visits
epochs in order, follows A's recorded calls and checks each output in
row-major order. **Next difference** and **Previous difference** move
between offsets, including across calls and epochs.

Choose **Inspect tensor**. Each grid cell shows a rounded absolute error.
Select a cell to read the precise A and B values, error and allowed error.
**Next page** leaves that selection in place. **Show selection** returns to
its page. Choose **Return to comparison**.

For example, in an output of shape `8 × 4 × 16`, offset 267 is coordinate
`[4, 0, 11]`. The offset starts at zero. In this tensor the first index
identifies the fifth evaluation item.

## 4. Try a stricter threshold

Set **Absolute** and **Relative** to zero and choose **Compare**. Every
nonzero difference now counts. Restore the defaults of `1e-6` and `1e-5`
and compare again. You can restrict the scan to a single epoch with
**All epochs**. **Discard edits** restores the applied tolerances and
keeps your chosen epoch.

A finite pair is flagged when `abs(B - A) > Absolute + Relative × abs(A)`.
For A equal to 2, the default allowance is 0.000021. Equality passes.
**Swap** changes the reference. With A equal to zero, only the absolute
tolerance contributes. A nonfinite observation always counts as a failure.

## 5. Compare parameter gradients

1. Select **Parameter gradients**. Keep the same A and B recordings.
   Choose **Compare** if prompted.
2. Check **Tensor coverage**. Alignment describes the runs and their
   inputs. Coverage tells you how many named tensors could be paired.
   For example, a missing 16 × 16 query gradient removes 256 comparisons.
   A gap can hide an earlier change.
3. Choose **Epoch 1**, **Transformer Encoder** and `self_attn.W_q`.
   This matrix produces attention queries. Click offset 17 on the plot.
   Both runs here show about 0.000324. A positive gradient means that a
   small increase in that weight would increase the loss locally.
4. Choose **Inspect tensor**. In a 16 × 16 gradient, offset 17 is
   `[1, 1]`, the second row and second column of the weight matrix.
   Each coordinate identifies a parameter element. Repeated calls to a
   shared module contribute to one saved gradient for each parameter.
5. If differences exist, choose **First difference**. The debugger reads
   epochs in order, then module indices, parameter names and flat offsets.
   **Next difference** can move to another parameter or epoch.
6. To follow the gradients of individual pins during training, start a
   [backward history recording](studio-debugger-backward.md).

![Transformer Encoder query gradient at offset 17 with 102 of 102 tensors paired across three epochs](images/studio-debugger-gradients-1.0.8.jpg)

If capture was off, enable **Gradients** before recording again. Multiple
losses disable this gradient capture. Check the capture budget for skipped
tensors. Layers without parameters, such as Flatten, appear under
**Forward outputs**.

## What the result covers

Layer capture runs a separate evaluation pass after each scheduled epoch.
The saved gradients describe that fixed batch. The optimizer can use other
examples or accumulate several batches. These snapshots cannot establish
the actual order of backward calls or the cause of a change. A live
backward watch pauses on the incoming gradient. **Backward history**
records pin values from the actual first training batch of each eligible
epoch when enabled before training.

Only a matching resume epoch supplies an update number. The view
limits inspection to eight million paired values and 128 MiB per capture
per run. Check the gap messages and try one epoch for a large recording.

Keep the recordings for [tensor watches and live breakpoints](studio-debugger-watches.md)
or restore your previous capture settings.
