---
title: Trace a sample from a training curve
description: Inspect a saved batch, compare fixed evaluation items and check the evidence behind a dataset split.
type: tutorial
area: training
audience: user
status: experimental
since: 1.0.8
owner: training
last_reviewed: 2026-12-31
related:
  - studio-debugger.md
  - studio-debugger-backward.md
  - studio-debugger-sample-detail.md
  - ../user-guide/training/studio-debugger.md
---

Use a training point to inspect a recorded batch. Then follow a fixed item
across epochs and check how the data was split. A point summarizes the
epoch. It cannot tell you which row caused a change in loss.

## Record a short run

1. Open `examples/cyxgraph/review_sentiment_classifier.cyxgraph` in a local
   project. The example uses `examples/datasets/review_sentences.csv`.
   Check that **Data Input** points to that file and selects `sentiment`
   as its text label. **Data Split** requests stratification with seed `42`.
   Leave the split label empty to use the source selection.
2. Open **View > Panels > Studio Debugger**. In **Layer capture**, select
   **Record backward history**. The choice applies to subsequent runs in
   this session. The recording can contain targets, scores, row IDs,
   transform decisions and individual loss terms.
3. For evaluation, select **Training** and set **Every N epochs** to `1`.
   Select **Batch of 8** and include **Activations**. Close the popover.
   The **Layer capture** button now includes **+ pins**.
4. Press **F5** and wait for training to finish. If preparation stops for
   [device verification](../main-window/training-dashboard.md#if-the-training-device-needs-verification),
   verify the device and press **F5** again. In Studio Debugger, open
   **Choose recording** beside **Saved runs**. Select the training run
   by its time and the last six characters of its ID. Hover over the
   entry for the full ID. Confirm the ID under **Training history**.
5. Select **Replay > Sample trace**. If the canvas now contains a
   different graph, the data path still describes the saved graph.

## Explore a recording visually

1. In **Replay > Sample trace**, choose **Visuals**. In a narrow dock,
   use the view list and expand **Visual inspector** for the selected values.
2. Select **Prediction changes** and choose a second saved epoch. Read
   each line from the open circle (earlier) to the filled dot (later).
   Select an item to see its target, predicted classes and change in target
   probability. A rise from 60% to 65% is `+5` percentage points. The
   dashed 50% guide appears for two classes. Check how many target classes
   appear before drawing conclusions about the whole dataset.
3. Choose **Inspect fixed item** to open the item in the active replay
   epoch. For a graph with several losses,
   [compare the prediction heads](#compare-prediction-heads) separately.
4. Return to **Visuals** and select **Gradient coverage**. Choose a pin
   and select a cell. Rows start at slot 1 and columns at index 0.
   A striped `x` means the value is missing. A recorded zero shows `0`.
   Use **Both epochs** for a shared range when a matching call and shape
   exist. **This epoch** uses the current peak. Check the row ID and
   target before comparing slots. Shuffling can put a different sample
   in the same slot. Choose **Inspect pin** to follow that element.
5. In **Visuals > Backward path**, choose **Next** or **Previous** to
   follow the recorded returns. Click the timeline and press the left or
   right arrow key to step one event at a time. The arrows in the graph
   show the forward connections.
   Drag with the middle mouse button to pan or choose **Fit graph**.
   Select a node to jump to its first return. Check the current pin and
   call, then choose **Inspect event** to examine the first batch slot.
   To see several connections light up together, repeat with the
   [branching example](studio-debugger-backward.md) and select the
   shared output. Only nodes with recorded returns appear on the map.

## Compare prediction heads

A prediction head is the output feeding a loss. Two heads can disagree
on one item even when they share an optimizer and a target.

1. Open `examples/cyxgraph/branching/blobs_auxiliary_loss_classifier.cyxgraph`.
   Check that the data source points to `examples/datasets/metric_blobs.csv`.
   In **Layer capture**, keep **Training**, **Batch of 8**, **Activations**
   and **Every N epochs** set to `1`. You can leave **Record backward
   history** off for this comparison.
2. Press **F5**. After training, select the new run beside **Saved runs**.
   Open **Replay > Sample trace > Visuals > Prediction changes**.
3. Select a later replay epoch and choose **Compare with Epoch 1**.
   Read the counts for **Main loss** and **Auxiliary loss**. Each counts
   changes in predicted class among fixed items with usable targets and
   scores at both epochs. The loss weights affect training. They do not
   combine these predictions.
4. Choose **Class changed** and select an item. **Corrected** means the
   later prediction matches the target. Choose **Same item** to see the
   other head on that source row. Try **Target fell** to find cases where
   the target probability dropped even if the predicted class stayed the same.
5. Expand **Evidence & mapping** to check the output pin and call.
   Choose **Inspect fixed item**, then **Trace this result** to start at
   that output in the active replay epoch. Use **Show all items** to leave
   a filtered selection.

If a comparison is unavailable, check the reason for that head. An older
multi-loss recording can show raw scores without a rule for interpreting
them. A missing output, changed call, unverified row order or separate
target also prevents pairing. Choose the other saved epoch to inspect
what remains. Record a new run to capture missing evidence.

## Inspect a training row

1. On **Loss**, select a training point in the first eight epochs.
   If points are close, choose **Training** in the series menu.
2. In **Sample origin > Training batch**, select a row. Each cell shows a zero-based
   row ID in batch order. The slot identifies this occurrence even if a
   sampler repeated the row. In a narrow view, scroll down to **Sample
   inspector**. If the inspector fills the panel, select **Workspace**
   to return to the curve.
3. Read the target and predicted class when available. **Derived cross-entropy**
   is the negative log probability of the target. It can differ from the
   training objective because of weighting, regularization or reduction.
4. Expand **Loss input gradient** and **Loss contribution** in the inspector.
   Compare adjacent slots with **Next** above the row grid.
   The bars share the largest recorded magnitude for this batch and loss
   head. The numbers keep their signs. A different batch can change the scale.

For a repeated row, use the slot buttons above the grid to compare its
draws. **Draw in pass** counts from one across the pass. Selecting the
current epoch again keeps your choice. Switching epochs loads a different
batch. Start with the [recorded decisions](studio-debugger-sample-detail.md#follow-other-inputs)
before comparing two occurrences.

Backward history keeps batch 1 of epochs 1 through 8, with at most 128
gradient values per pin. For ten scores per row, that covers twelve whole
rows and eight entries of the thirteenth. An amber striped cell with a
`~` marks partial coverage. A gray striped `x` means no values were saved. Treat missing values as unknown.

Training targets and scores require a supported single-head cross-entropy
batch with a two-dimensional output and at most 4,096 scores. Older runs
can have gradients alone. Sparse CSR and preference training do not record
this batch history. Device reads can slow captured batches.

To follow a gradient across pins, check a crop or account for a row's
share of the loss, [inspect a training slot](studio-debugger-sample-detail.md).

## Compare the same evaluation item

1. Choose **Fixed evaluation**. Select **Next mismatch** to find an
   incorrect prediction if one exists. An amber `x` marks a mismatch,
   a green `+` a correct prediction and a gray `?` an unknown result.
   Note the item number, source index and target probability.
2. Select **Next epoch**. Compare the same item. This pass evaluates
   fixed inputs with the saved model. The training batch can contain
   different rows. A missing snapshot leaves the item unavailable.
3. Select a validation point. **Validation** shows the epoch summary
   and, when captured, individual rows from that pass.
   [Compare validation heads](studio-debugger-sample-detail.md#compare-validation-heads)
   to inspect the predictions and loss shares. A fixed item can come from any split.

For example, in a two-epoch sentiment recording, **Next mismatch** selected
item 3, source index 2. The positive target rose from 44.40% to 46.96%.
The model still predicted negative both times. The item belonged to the
training split even though it was inspected in evaluation mode. Your
predictions will depend on the run.

## Check split evidence

1. Open **Split audit** on your new recording. Check **Requested** and
   **Applied policy**. For this graph, expect **Stratified** and **By class**.
   The engine assigns rows before the tokenizer learns its vocabulary.
   The loader can shuffle training batches without changing those assignments.
2. Compare the prepared counts with this table. The review file has 1,500
   examples of each class. Other datasets can have different proportions.

   | Split | Negative | Positive | Total |
   | --- | ---: | ---: | ---: |
   | Training | 1,200 | 1,200 | 2,400 |
   | Validation | 150 | 150 | 300 |
   | Test | 150 | 150 | 300 |

3. Choose **Compare** and select a reference by time and run ID.
   Hover over a choice for the graph name. Your active epoch and item stay
   selected. Use **Review split** to preview that recording and **Back to
   comparison** to return. The inspector stays on the active run.
4. Read the verdict before comparing totals. **Rows cannot be aligned**
   means a dataset key is missing or different. Even matching ordered
   roles cannot identify the same sample across these runs.
   **Assignments differ** means the same dataset key has a different
   sequence of roles. **Recorded split matches** still allows a different
   batch order. Expand **Full recording keys** to check both runs.
5. In **Inspector**, choose **Fixed evaluation**. Read the source index,
   source node when recorded, and split. Separate files can each have
   row zero. Follow the saved graph connections to see which input
   supplied each role. When **Source file** appears, switch between the
   recorded inputs to check the same local index in each. A row can be
   unknown in a shorter file. Only the input marked **(evaluated)** has
   saved predictions. **Full split unverified** can still mean all eight
   fixed items have a recorded role.
6. Choose **Training batch**. Select a slot and check the recorded values
   under **Loss input gradient**. When the selected row occurs more than
   once, **Slots in this batch** lists up to 16 occurrences.
7. In **Audit**, choose **Overview** and open **What was recorded?**. For supported single-source
   image and audio runs, check the indexed total and exclusions. A quality
   check can exclude an image before assignment. Decoding can fail after
   assignment. For example, if the index accepts a truncated image and
   decoding fails later, only its assigned split loses an item. The
   other images keep their roles even when the index rejected nothing.
   Each list retains up to 64 source indices. Older runs can
   lack this evidence. **Graph** shows saved connections for the selected
   loss when its backward call is available.
8. Return to **Node replay** to inspect saved calls. Clear **Record
   backward history** in **Layer capture** when finished.

## Investigate a split

Open **Replay**, select **Sample Trace**, then choose **Split audit**.
**Audit** starts with the active recording. If space is tight, use the
drop-down to change the view. Check the run ID before reading the results.
A missing check means the recording cannot answer that question.

### Check for leakage

In **Leakage**, look at **Train / Validation** and **Train / Test**
separately. When a graph supplies separate tables, the launcher can check
a common ID column, up to one million rows per source. Without one, it
can check exact matches of features and label up to 20,000 rows combined.
A detected match can block launch before an epoch exists. In that case,
read the launch message. There is no new epoch to replay.

A missing ID, an incomplete scan or a size limit leaves the result open.
Validation and Test have no independent comparison. A successful ID check
says nothing about similar content under different IDs. Repeated draws
within the same training batch are a sampling question. Inspect their
slots in **Inspector** before changing the split.

### Find overlapping forecast targets

1. Open `examples/cyxgraph/timeseries/airline_passengers_dense.cyxgraph`.
   Enable **Record backward history** in **Layer capture** and train.
2. Open the saved run and choose **Time**. Select a window near the
   boundary. Window numbers and source positions start at zero. The input
   history can be shared even when each target belongs to just one role.
3. For a multi-step forecast, match the final Dense width to the number of
   targets. If two roles predict the same source row, use **Next** and
   **Previous** to step through the pairs. Choose a partner to highlight
   the exact shared interval on both windows. **Inspect other window**
   changes which side you are reading.
4. Check the excluded count. A boundary rule can drop a window whose
   targets straddle two roles. The comparison ignores excluded windows.
   It uses inclusive source positions, without assuming calendar dates.

To reproduce a boundary case, work in a copy of the airline graph. Set
the input width to 14, label width to 3, shift to 1 and final Dense width
to 3. Keep the 80/10/10 split. Train once with the **Window boundary
policy** set to `targets_within_partition` and once with `window_rows`.
With the 144 monthly values, the first policy excludes four windows.
The second keeps all 128 and shows six overlapping pairs. For example,
W101 and W102 share target positions 116 and 117.

The recording keeps up to 128 spans, favoring changes of role. A shared
target in that subset is evidence of overlap. Zero matches in a subset
cannot establish that the whole series is separated.

### Check whether a speaker crosses roles

Open `examples/cyxgraph/noise_removal/noise_removal.cyxgraph` and inspect
the **Voices** input. Its manifest groups clips by speaker. In a recorded
run, open **Groups**. Read the number of checked assignments first, then
compare the requested shares with the achieved shares. Keeping one person
in one role can change the row proportions. For example, with four speakers
and 100 clips each, assigning two speakers to Train and one to each
held-out role gives 50/25/25 even if you requested 80/10/10.

Each matrix row represents one anonymous group. Counts in two columns
mean the group crossed roles. Shared groups appear first. The matrix
shows up to 24 examples. The totals summarize all checked keys. Whole-class
splits can also report group counts. Missing keys or partial coverage
leave separation unverified.

### Check how a transform was fitted

1. Use the [numeric preparation example](studio-debugger.md#follow-a-missing-value-through-a-table)
   and record training. In **Fit history**, select the affected column.
2. Choose **Fill missing** and expand **Verify calculation**. The observed
   Train mean leaves out missing inputs. The mean across all observed
   roles shows how including held-out data could change the result.
3. Choose **Normalize**. The prepared Train count can be higher because
   the filled values reach the loader. Compare the measured coefficients
   with the recomputed mean and population standard deviation. This check
   requires a complete row mapping and supported per-feature statistics.
   Agreement alone cannot prove which rows contributed.
4. Expand **Row map**. Choose a cell or step through the rows. An outline
   marks an input missing at the source. Use **Open row history** to see
   the same feature and row in **Runtime**. Choose **Split audit** to return.
   The map selects a preparation row independently of the prediction in
   **Sample inspector**. A prepared row may have no recorded prediction.

The numeric history retains up to 2,048 rows, 128 fields and 8,192 values
in total. With a partial history, read the summaries as a sample. For
supported wide tokenizer output, **Fit history** shows the vocabulary
source and available record counts. If fitting used all input rows,
check whether the graph held any of them out later. A loaded vocabulary
does not reveal its original fit rows. No words or individual fit IDs are
stored in this audit.

If preparation cannot find the requested label, inspect the connected
**Data Input** and **Data Split**. A split label overrides the input label.
For a renamed column, check the mapping back to the source. A target created
by a formula may be unavailable when the engine first partitions the rows.

Repeat with `examples/cyxgraph/cats_dogs_classifier.cyxgraph` or
`examples/cyxgraph/speech_command_classifier.cyxgraph` using the image
or audio data required by that example. Check which evidence each source
supplies before comparing runs.
