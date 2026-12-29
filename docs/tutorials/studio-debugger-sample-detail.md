---
title: Follow training and validation samples in Studio Debugger
description: Trace a gradient across pins, inspect transformations and compare validation outcomes across loss heads.
type: tutorial
area: training
audience: user
status: experimental
since: 1.0.8
owner: training
last_reviewed: 2026-12-24
related:
  - studio-debugger.md
  - studio-debugger-sample-trace.md
  - studio-debugger-backward.md
---

Use this walkthrough when a batch loss jumps or two appearances of a
sample behave differently. The inspector reads the selected recorded pass.
It does not rerun the model or draw another random crop.

## Record a batch

1. Open `examples/cyxgraph/branching/blobs_auxiliary_loss_classifier.cyxgraph` in a local project.
   Confirm the loader points to the example data.
2. In **Studio Debugger > Layer capture**, enable **Record backward
   history** before pressing **F5**. Follow the
   [recording instructions](studio-debugger-sample-trace.md#record-a-short-run)
   to open the finished run in **Replay > Sample trace**.
3. Select a training point on the loss curve, then **Training batch**.
   Choose a cell. The number identifies a row. The **slot** identifies
   its position in this particular batch, starting at 1. If the sampler
   picked the same row twice, inspect each slot separately.

The inspector follows the selected slot across the three views. In a
narrow dock, scroll down to **Sample inspector**. Changing epochs loads
another batch. Check the row ID again before comparing values.

## Follow a pin through a branch

1. Choose **Selected pin**. Start at **Loss input**. **Earlier** and
   **Later** move in recorded backward order. **In** and **Out** refer
   to the node's forward connections. The event number distinguishes
   observations of the same node.
2. Follow **Source** to the output feeding that loss. Use **Inspect
   input** to cross the node. Use the event list to find the shared
   output upstream of both heads. Check the node number against the
   saved graph if the compiled layer has a different name.
3. Choose an **Element**. Positions start at zero. Ctrl-click the slider
   to enter one. A direct connection with matching shapes preserves
   that position. When the debugger cannot map positions, it starts
   at zero. A dense input and output generally have different coordinates.
4. Under **Branch sum**, compare each return with the saved output.
   Select a **Return** to follow its branch. A shared pin can receive
   gradients from both losses. The optimizer uses both weighted losses
   in this example. It does not choose a winner.

Open **Precision and residual** to check the sum minus the saved output.
The test uses unrounded numbers and accepts an absolute residual up to
`1e-6 + 1e-5 × abs(saved output)`. A missing term or ambiguous call prevents a
verdict. The bars show magnitude and the numbers retain their signs.

History covers the first batch of epochs 1 through 8, up to 512 events
and 128 gradient values per pin across the batch. A striped cell marks a
partial or absent slice. **No derivative** has a different meaning.
For example, an embedding can learn weights even though discrete token
IDs have no derivative. Follow **Inspect output** to see the next tensor.

## Account for the loss

1. Select **Loss contribution**. Switch between the main and auxiliary
   heads. Check **Head weight** for each. In this example their weights
   are 1 and 0.3.
2. Read **Row term**. For cross-entropy it already includes the configured
   class weighting and label smoothing. Divide it by the saved mean divisor, or by 1
   for a sum. Multiply by the head weight once. For example, a row
   term of 0.8, divisor of 4 and head weight of 0.3 contribute 0.06.
   An ignored row contributes zero to that head.
3. Compare **Sum of row contributions** with **Recorded weighted head**.
   **Largest magnitude** selects the largest absolute contribution.
   Combined totals require exact terms for every head. These totals
   cover the recorded batch before separate regularization. The point
   on the curve summarizes the epoch.

The debugger records row terms from the ArrayFire loss calculation for
two-dimensional cross-entropy and negative log likelihood (NLL), MSE,
L1, Smooth L1, Huber, binary cross-entropy (BCE) and BCE with logits.
For a multi-value target the term sums the included elements in that
row. **Row share of divisor** shows how much the row adds to a mean.
For example, two real steps with three features each add six to the
divisor. Padded positions add nothing. A zero divisor has no defined
share. See **Transition** for Smooth L1 and Huber and **Positive weight**
for BCE with logits. The limit is 4,096 rows per batch and 16 heads. It shows up
to 128 class weights. Unreduced losses, unsupported objectives and
undefined reductions have no exact scalar attribution. **Derived
cross-entropy** uses saved class scores alone and can differ from the
training term. A missing gradient does not invalidate a saved loss.

## Check an image transformation

1. Open a copy of `examples/cyxgraph/cats_dogs_classifier.cyxgraph`.
   Between **Resize** and **Normalize**, insert **Random Crop** with
   width and height 64 and padding 4, then **Horizontal Flip** with
   probability 0.5. Keep the existing data and label connections.
2. Record a new run. In **Training batch > Transform history**, select
   the crop. Compare its coordinates across slots. Choose the flip to
   check whether it ran. The stage controls change the operation.
   The controls above the row ID change the slot.
3. Expand **Prediction route** in **Saved graph**. **Inspect event**
   opens a unique backward call. An image operation can run without a
   backward event. A saved connection alone cannot establish a draw.
4. Select **Validation** and choose a row. In **Sample inspector**,
   expand **Transform history**. In this example the 64 by 64 crop
   uses the center of the padded image at x 4, y 4. The flip reads
   **Skipped for validation**. The graph still contains both operations.
   Their recorded decisions depend on which pass ran.

This history starts at the prepared image. It covers up to 32 stages
and the first 128 slots, including recorded mixing partners when
available. Earlier preparation and older recordings
can have graph connections alone. No raw image is saved by this feature.
When the recording exceeds the 4 MiB limit, optional details are dropped
first. Device reads can slow the captured batch. Clear **Record backward
history** when finished.

## Follow other inputs

Open **Training batch > Transform history**. Choose a stage to see the
recorded input, output and decision. Compare the same reader row at two
slots before concluding that the model saw identical inputs.

| Input | What to look for |
| --- | --- |
| Table | A resident lookup, a gather for this batch or streamed Parquet. Check whether feature normalization or target scaling ran. |
| Text | Compare real token count, pad count and runtime length. A table row containing only padding can have runtime length 1. |
| Audio | Compare newly computed features with reused features. Check valid and padded frames and the normalization mode. |
| Forecast | Read the target span and, when available, the source window and segment. A prepared row number can differ from its first input index. |

A prepared token table does not establish how many tokens the tokenizer
removed. An audio augmentation stage can run without a saved draw for
each clip. Use the reported stages only. The debugger stores no raw text,
audio or images in this history.

## Compare validation heads

1. Record the branching example above. Select **Replay > Sample trace**,
   then a validation point on the curve. Choose **Validation** if the
   two series overlap. Check **Captured rows** before interpreting counts.
2. Choose **Head 1**, then a reader row. Under **Sample inspector**, compare
   target, prediction and target probability. Switch to **Head 2**.
   Follow the same reader and occurrence. The small loss curves share a
   scale. Hover for the head's loss and metric, or click a point to
   inspect that epoch and head. The main loss curve keeps the combined
   result. A correct main prediction can
   coexist with an incorrect auxiliary prediction.
3. Select **Mismatches** and **Next mismatch**. For scalar regression,
   set the absolute error threshold and select **Large errors**. Navigation
   stops when the only flagged sample is selected. If a sample leaves
   the filter, use **Show all captured rows**. **First batch only** changes
   the list without changing the recorded totals.
4. Open **Transform history** in the inspector. Check the batch and slot.
   Change epochs using the replay curve. When the same reader occurrence
   and loss input were saved in the previous epoch, compare the two
   terms and the previous prediction. A missing occurrence stays unavailable.
5. Open **Check the epoch reduction**. The debugger divides the row term
   by the batch divisor and multiplies by the head weight to give
   **Weighted batch share**. It multiplies that share by the batch's
   weight in the pass and divides by the epoch divisor to get
   **Weighted epoch share**. **All heads** adds that row's shares when
   all terms are available. The weighted epoch loss covers the full pass.

The first 128 validation rows in epochs 1 through 8 can be saved with
**Record backward history**. A partial list cannot verify the full sum.
This view supports row batches with reader IDs. It excludes sparse CSR,
preference pairs and sequence tagging or next-token passes. A multi-value
regression target can have a loss term without a single predicted value.
Regression predictions use the units seen by the loss. The epoch MAE can
use the original scale.

Validation runs forward only. **Fixed evaluation** uses a separate set
of examples. Held-out test results do not enter this view. An older
recording can show the epoch summary alone. Enabling capture later
cannot recover missing predictions.
