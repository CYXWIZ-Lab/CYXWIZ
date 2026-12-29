---
title: Follow training and validation samples in Studio Debugger
description: Trace a gradient across pins, inspect transformations and compare validation outcomes across loss heads.
type: tutorial
area: training
audience: user
status: experimental
since: 1.0.8
owner: training
last_reviewed: 2026-12-29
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

The inspector follows the selected slot across the detail views. In a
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

## Trace a result to its inputs

1. In **Replay > Sample trace > Sample origin**, select **Training batch**.
   Choose **Selected pin**, then select the shared output from the
   [branching example](#record-a-batch). Choose the first slot and a saved
   element. Write down the event number and signed gradient.
2. Select **Trace this result**. Playback pauses. Expand **Selected result**
   in a narrow dock. Check the epoch, row ID, slot and starting element.
   If you started outside **Selected pin**, the trace starts at element zero
   of the selected loss input.
3. In **Returning gradients**, compare **Sum** and **Recorded**. Both
   branches contribute to this pin. **Residual** is the sum minus the
   recorded gradient. It does not measure the change to a weight.
4. Select **Next consumer** and choose a head. **Previous input** goes
   towards the producer. Both labels follow the forward graph even when
   you inspect gradients. Green marks the selected path, blue marks other
   paired pins and grey shows wiring without a verified pair.
5. In **Inspector**, select **Open recorded tensor**. The page contains
   up to 64 retained values for the selected row. Select a value or type
   a zero-based **Index**. Expand **Node Debug - saved call** to check the
   call, pin, event and tensor offset. **Back** restores the previous
   selection. **Return to result** restores the original sample.

To investigate a prediction, switch to **Fixed evaluation** and select
an item. Choose **Trace this result** again. The starting index is the
target class when known, otherwise the predicted class. For a softmax
classifier, **Logit** shows the raw class score and **Probability** shows
its share after normalization. A fixed item has no training update.

For example, a cat image in a two-class recording had a target
probability of 21.91%. Changing **Index** from 0 to 1 showed the dog
score of 1.168575 and a probability of 78.09%. Check **Open recorded
tensor** for the raw score. The two scores remain available even if
the recording says **Wiring only**. In that case, the debugger lacks
a verified pair of pin IDs for the connection.

### Follow a merge

Select a merge in the recorded graph. Check **Index** in the inspector
before choosing **Previous input**.

- At **Add**, the same position can lead back to both contributing
  branches. In a residual block, choose the main path or the skip
  connection. Use **Back** to inspect the other one.
- At **Concatenate**, a saved slice determines which input owns a
  position. For two feature vectors of length 32 and 16 joined along
  the feature axis, output index 31 leads to the first input at 31.
  Index 32 leads to the second input at 0, and 35 leads to it at 3.
  Check the highlighted path and **Exact slice** as you change the index.
- On an output that feeds two loss heads, **Returning gradients** shows
  the individual signed contributions. A negative contribution can
  partially cancel a positive one. Compare the sum to the recorded
  value at that same position.

The trace needs retained values for that row and position. **Values in
row** counts the available entries in the selected sample. **Saved in
batch** counts entries across all samples. For example, a batch may
keep only 128 of 512 entries while its first row still has all 16.

A dense output can depend on many input positions. Choose an input pin
to inspect it separately. A matching number cannot identify a repeated
call. A missing recording cannot prove that a branch was skipped. When
a value is non-finite, inspect the available inputs on each branch.
The first observed failure can be earlier than the selected result.
Incomplete inputs leave its origin unknown.

**Focus in Studio** requires the same project, revision, nodes, pins
and connections. If you edited the graph, you can still inspect the
saved result without changing the canvas.

Reopen the project and choose the same run in **Saved runs**. A change
to Data Input's memory estimate alone keeps **Focus in Studio** available.
For an older training run, the debugger needs a matching checkpoint in
the project's `checkpoints` folder to verify that difference. If you see
**Graph revision changed**, check the source, label column and layer
settings. Use **Open recorded tensor** to read the saved values without
running the model again.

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
| Table | Check for a resident lookup, a gather or a streamed Parquet row group and offset. Check feature normalization and target scaling. |
| Text | Compare encoded and kept IDs when the tokenizer retained both counts. A row containing only padding can have runtime length 1. |
| Audio | Check valid frames, padding and reuse. Look for gain, noise, echo and masked frame or frequency ranges where recorded. |
| Sparse | Compare the saved row and nonzero count. Reader history alone supplies no pin gradient. |
| Forecast | Read the target span and, when available, the source window and segment. A prepared row number can differ from its first input index. |

An exact fit and a truncated sequence can fill the same number of positions.
For example, if a tokenizer encoded 83 IDs and kept 64, it dropped 19.
If the original count is missing, truncation stays unknown. Copying the
prepared table or reading it back from disk can lose that count.

The stage count shows how far the recording goes. A run with 35 stages
can retain the first 32. Check the omitted range before drawing a
conclusion about the final input. Earlier recordings can have an unknown
total. No raw text, audio or images are added to this history.

## Check what you can replay

1. In **Sample origin**, choose a training slot, validation occurrence or
   fixed item. Read the source node and reader index together. Row 7 in a
   validation file can refer to a different example from row 7 in training.
2. Use **Open row history** when available to inspect the matching source
   and split in **Runtime > Data preparation**. Otherwise keep the index
   local to the reader.
3. Open **Replay checks**. Saved evidence is available without loading
   training data. Re-evaluating a model needs a matching graph and inputs.
4. To check an optimizer update, follow the
   [checkpoint verification steps](studio-debugger-watches.md#5-check-what-an-optimizer-checkpoint-can-prove).
   Checkpoints cover training steps. A successful comparison cannot supply
   a missing crop or recover a discarded token. Switching slots or heads
   clears the previous check.

For a local table, verification checks the file, prepared rows and schema.
A stream also needs matching Parquet bytes, row groups and reader budget.
With separate files, every supplied role needs its own unambiguous binding.

### Check what a reopened reader can verify

A window or sparse row number starts at one. **Reader index** starts at
zero. For example, window 5 has reader index 4. A tokenizer can produce
several windows from one document. Use the source link only when the
recording retained that mapping.

| Reader | What has to agree with the recording |
| --- | --- |
| Image folders | Ordered files and contents, class order and labels, graph settings and prepared image cache |
| Audio clips | Recording bytes, clip order, groups, labels, exclusions, sample rate, clipping settings and prepared audio cache |
| Sparse features | Ordered columns and feature names, row offsets, stored values, labels and partition assignments |
| Token windows | Prepared data, vocabulary, target and mask columns, padding and ignored targets |
| Streamed token windows | The window checks plus the physical Parquet file, row groups, schema and memory budget |

In **Replay > Node replay**, scroll past the curves to **Optimizer state**.
Choose a later **Resume** point, then scroll below the parameter values to
**Replay verification**. In a narrow panel, the **Checkpoint** result
appears below **Local inputs** and **Saved recipe**.

After a restart, all three checks begin at **Pending**. Matching inputs
and a rebuilt recipe let you run **Verify replay**. Only that step compares
the private training result with the retained checkpoint. Switching
samples or epochs clears the result. If the first **Resume** point has
no earlier checkpoint, choose a later point.

If the graph needs a prepared table or sparse features, restore the matching
cache or open the same prepared result on the canvas. The debugger reads
the result privately. It cannot infer missing features from the raw file.
For images and audio, keep the prepared cache with the original source.
Replay checks the prepared bytes on the recorded device. A missing set
keeps the checkpoint read-only. Replaying a sparse run on CUDA groups
weight gradients by feature in a repeatable order. The NVIDIA Dense
provider also combines partial gradient sums at higher precision.
Older recordings can differ when the order or precision of additions changes.

Older recordings without reader evidence, paired speech, preference pairs
and separate augmentation recordings remain available for inspection.
A read-only message leaves the saved observations intact.

### Reopen a run that uses separate files

1. Before training, connect each **Data Input** to its role on **Data Split**.
   Keep at least two **Resume** checkpoints. A **Best** checkpoint alone
   cannot verify the next update.
2. After restarting, open the same project and graph on the recorded
   device. Choose the recording in **Saved runs**, then select a later
   **Resume** point in **Replay**.
3. Choose **Load local data** if offered. Wait for all the connected
   sources, then choose **Check local inputs**. A supplied validation or
   test input with no label of its own inherits the training label.
4. Choose **Rebuild recipe**, then **Verify replay**. For example, with
   11 updates per epoch, the engine can start from step 22 and compare
   its private result with step 33. A match covers model parameters,
   optimizer state and training cursor. A run with a scheduler also
   compares its saved state. **Reset check** clears the result without
   changing the recording.

If the check reports a changed input, compare each file with the version
used for training. Matching row counts and file sizes are insufficient.
For streamed Parquet, also check whether the file was rewritten with a
different row-group layout or the data budget changed.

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
