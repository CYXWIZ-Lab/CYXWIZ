---
title: Trace a gradient through two branches
description: Record a backward pass, inspect the two contributions to a shared activation and compare corresponding pins across runs.
type: tutorial
area: training
audience: user
status: experimental
since: 1.0.8
owner: training
last_reviewed: 2026-12-28
related:
  - studio-debugger.md
  - studio-debugger-differences.md
  - studio-debugger-watches.md
---

Trace one value from a shared ReLU back to the two branches that supplied
it. Allow about 10 minutes. Use a local project and the
[branching examples](../../examples/cyxgraph/branching/README.md).
The classifier uses eight features from `examples/datasets/metric_blobs.csv`.

## Why do two loss wires enter Adam?

![The shared ReLU branches into a longer main classifier above and a shorter auxiliary classifier below. Both loss nodes feed one Adam optimizer.](images/studio-debugger-two-heads-1.0.8.jpg)

Follow the green connections from **Shared: ReLU** to the two loss nodes.
The yellow connections carry the same class labels from the loader to
both losses.

Both heads predict the same four classes. The main head uses another
Dense layer and ReLU before classification. The auxiliary head predicts
directly from the shared ReLU, giving that earlier layer a shorter path
for feedback. One Adam optimizer updates the model using
`main loss + 0.3 × auxiliary loss`. The two gradients add at the shared
layer. Neither head is discarded when the other makes a better prediction.

In the **Training Dashboard**, compare **Main loss** and **Auxiliary
loss** with **Total loss**. For example, a main loss of 0.60 and an
auxiliary loss of 0.40 give a total of 0.72. **Accuracy** comes from
the main head. The dashed lines show validation losses.

With best-checkpoint restoration enabled, the engine can restore both
heads and their shared layers from the epoch with the lowest validation
loss. In the three-epoch example below, the best checkpoint was epoch 3.
Both branches remain part of that checkpoint.

## 1. Record a training batch

1. Open `examples/cyxgraph/branching/blobs_auxiliary_loss_classifier.cyxgraph`
   in your project. Keep its dataset path valid. Press **F7** to compile.
2. Open **View > Panels > Studio Debugger**. In **Layer capture**, select
   **Record backward history**. The choice applies to subsequent training
   runs in this session, independently of evaluation snapshots.
3. Return to the canvas and press **F5**. Wait for training to finish.
4. In **Studio Debugger**, choose **Saved runs**. In **Overview > Runs**,
   choose **Compare** on the new training run.
5. Open **Numerical differences > Backward history**. The debugger reads
   **A** on its own. In a narrow dock, expand **Choose runs and tolerances**
   to change **A** or add **B**. Choose **Inspect** after changing A alone.
6. Select an epoch and a pin. Check the event number and retained value
   count in **Inspector**. The value at the selected offset follows the pin.

The debugger records the first training batch in each of epochs 1–8.
It keeps up to 512 pin observations per batch and the first 128 float32
values per pin. Reading device values can slow these batches. Sparse CSR
and preference training do not record this history.

## 2. Check the sum

1. In **Backward order**, select the shared ReLU output, **OUT 12** in
   the live example below. The number is the pin ID in this graph. Slot
   numbers count from one within each operation. Older recordings without
   a pin ID show only the slot.
   The numbers show when the host observed each pin during backward.
   Several pins can belong to one call. These numbers cannot tell you
   when a GPU kernel finished.
2. In **Tensor values**, set **Flat index** to **0**. In **Gradient flow**,
   find **Contributions before sum**. Add the main branch value and the
   auxiliary branch value. The auxiliary loss already includes its weight
   of 0.3. Do not multiply it again.
3. Compare your result with **Sum** at the same index. Allow for rounding.
   **OUT** names a forward output. During backward it receives the gradient
   of the loss with respect to that output.
4. Select **Returns** on the shared ReLU input. This is the gradient sent toward the
   preceding layer. A ReLU can return zero even when the arriving value
   is nonzero. A missing value has no such numerical interpretation.

![Backward order with the auxiliary and main contributions, their sum at shared ReLU and the retained tensor values](images/studio-debugger-backward-1.0.8.jpg)

In this CPU recording, observation 8 contributes `0.000462635973` and
observation 10 contributes `-0.000713528076`. Their sum is approximately
`-0.000250892102` at observation 11. The debugger retained 128 of the
512 values in this 32 × 16 tensor. Your values depend on the batch and
initial weights.

### Watch the two contributions live

For a new run, open **Runtime > Breakpoints** and enable **Record backward
history**. Choose **Add a pin watch...**, select the **Auxiliary: Classes**
input with **Backward return** and choose **Gradient returns**. Start
**Train** and inspect offset `0`.

1. At the first stop, read the return to **Shared: ReLU**. The example
   below shows `0.000462636` on the auxiliary input.
2. Choose **Step next** until **Main: Dense** returns its input gradient
   to the same shared output. At the same offset it returns `−0.000713527`.
3. Step to the shared output's **Backward arrival**. The inspector shows
   `−0.000250891`, the sum of the two returns. **Go to match** takes you
   back to the first contribution while the worker stays at the sum.
4. Choose **Continue**. After training, compare the saved events by epoch,
   batch, pin and call. Live event numbers count observed tensors. Saved
   history also records loss returns, so its event numbers can differ.

![The debugger paused at the shared ReLU with its incoming gradient, the auxiliary input as the first hit and both branch returns in the observation list](images/studio-debugger-live-pins-1.0.8.jpg)

## 3. Compare another recording

1. Train again with the same project, graph, dataset, split and loader
   seed. Keep the same batch size and loss weights.
2. Refresh **Saved runs**. Open **Backward history** from **Compare**.
   Choose the original recording as **A**, the repeat as **B**, then
   choose **Compare**. Open **Run alignment and capture**.
3. Check the graph revision, objective weights and ordered row IDs. An
   **Unknown** source means a dataset or partition fingerprint is missing.
   Matching row numbers alone cannot establish that two inputs were equal.
4. If the debugger reports a difference, choose **First difference**.
   The scan follows A's recorded order. B can reach the matching pin at
   another position. Inspect the two values and their allowed error.
5. Use **Next gap** or **Previous gap** when coverage is incomplete.
   **Partial** means only a prefix was retained. A row can show differences
   and still be partial. **Missing** means a comparison was unavailable.
   An earlier unrecorded value could differ.
6. To trace another value, select the shared ReLU output and choose
   **Inspect tensor**. The grid shows absolute errors. Select a cell to
   see the actual A and B values, then choose **Return to comparison**.
   In the example above, offset 127 is row 7, column 15. Follow **Returns**
   to check the same position on the input. When no corresponding retained
   element exists, navigation opens the destination at its first value.

## 4. Follow a slice through Concatenate

Try `examples/cyxgraph/branching/blobs_split_heads_classifier.cyxgraph`.
Record a new training batch and inspect **A** alone. In a narrow dock,
choose **Backward history** from the dropdown under **Numerical differences**.

1. In **Backward order**, select the **Concatenate** output. Its 16
   columns consist of eight from Head A followed by eight from Head B.
2. In **Tensor values**, set **Flat index** to `8`. This is the first
   element of Head B in row zero. Under **Gradient flow**, follow
   **Returns** on the second input. The index changes to `0` in the eight-column
   tensor. The gradient value stays the same.
3. Follow **To Head B: ReLU**. Check that the same value arrives at
   its output. Use **Previous event** and **Next event** to walk the
   recorded order, which can alternate between branches.

You can also select **Concatenate** and use **Follow this element** to
reach the matching producer directly. Check the mapped index before
opening the link. **Open separately** starts at the first retained value.
An ambiguous producer call or missing slice prevents an exact link.

For a shared output, select its arrival and check **Contributions before
sum**. Compare **Sum**, **Received**, **Gap** and **Tolerance** at the
same index. A missing term or truncated pass leaves the result unverified.

The auxiliary classifier adds two contributions at one shared output.
Here each input gets its own slice of the arriving gradient.

Clear **Record backward history** when you finish. Older evaluation
snapshots cannot reconstruct these events. For weights and biases, use
[parameter gradient comparison](studio-debugger-differences.md).
