---
title: Trace a sample from a training curve
description: Inspect a saved batch, compare fixed evaluation items and check the evidence behind a dataset split.
type: tutorial
area: training
audience: user
status: experimental
since: 1.0.8
owner: training
last_reviewed: 2026-12-23
related:
  - studio-debugger.md
  - studio-debugger-backward.md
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
   this session. The recording can contain targets, scores and row IDs.
3. For evaluation, select **Training, every N epochs** with interval `1`.
   Select **A batch of 8** and include activations. Close the popover.
   The **Layer capture** button now includes **+ pins**.
4. Press **F5** and wait for training to finish. In Studio Debugger, open
   **Choose recording** beside **Saved runs**. Select the training run
   by its time and the last six characters of its ID. Hover over the
   entry for the full ID. Confirm the ID under **Training history**.
5. Select **Replay > Sample trace**. If the canvas now contains a
   different graph, the data path still describes the saved graph.

## Inspect a training row

1. On **Loss**, select a training point in the first eight epochs.
   If points are close, choose **Training** in the series menu.
2. In **Training batch**, select a row. Each cell shows a zero-based
   row ID in batch order. The slot identifies this occurrence even if a
   sampler repeated the row. In a narrow view, scroll down to **Sample
   inspector**. If the inspector fills the panel, select **Workspace**
   to return to the curve.
3. Read the target and predicted class when available. **Derived cross-entropy**
   is the negative log probability of the target. It can differ from the
   training objective because of weighting, regularization or reduction.
4. Under **Loss input gradient**, compare adjacent slots with **Next**.
   The bars share the largest recorded magnitude for this batch and loss
   head. The numbers keep their signs. A different batch can change the scale.

Backward history keeps batch 1 of epochs 1 through 8, with at most 128
gradient values per pin. For ten scores per row, that covers twelve whole
rows and eight entries of the thirteenth. Amber stripes mark partial rows.
Gray stripes mean no values were saved. Treat missing values as unknown.

Training targets and scores require a supported single-head cross-entropy
batch with a two-dimensional output and at most 4,096 scores. Older runs
can have gradients alone. Sparse CSR and preference training do not record
this batch history. Device reads can slow captured batches.

## Compare the same evaluation item

1. Choose **Fixed evaluation**. Select **Next mismatch** to find an
   incorrect prediction if one exists. An amber `x` marks a mismatch,
   a green `+` a correct prediction and a gray `?` an unknown result.
   Note the item number, source index and target probability.
2. Select **Next epoch**. Compare the same item. This pass evaluates
   fixed inputs with the saved model. The training batch can contain
   different rows. A missing snapshot leaves the item unavailable.
3. Select a validation point. **Validation** shows aggregate metrics only.
   A fixed item can come from any split.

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

3. Open an older recording if you have one. **Shuffled** describes the
   assignment made in that run. An earlier run had 1,205 negative and 1,195
   positive training rows, even though its total was also 2,400. Changing
   the graph keeps saved results intact. **Unverified** means the recording
   lacks evidence of the method. Resampling can change loader counts.
4. Return to **Node replay** to inspect saved calls. Clear **Record
   backward history** in **Layer capture** when finished.

If preparation cannot find the requested label, inspect the connected
**Data Input** and **Data Split**. A split label overrides the input label.
For a renamed column, check the mapping back to the source. A target created
by a formula may be unavailable when the engine first partitions the rows.

Repeat with `examples/cyxgraph/cats_dogs_classifier.cyxgraph` or
`examples/cyxgraph/speech_command_classifier.cyxgraph` using the image
or audio data required by that example. Check which evidence each source
supplies before comparing runs.
