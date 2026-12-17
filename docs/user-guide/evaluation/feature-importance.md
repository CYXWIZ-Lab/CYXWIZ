---
title: Measure feature importance
description: Find out how much each input column matters to the trained model, with permutation, drop-column or weight-based importance.
type: how-to
area: evaluation
audience: user
status: stable
since: 1.0.7
owner: evaluation
last_reviewed: 2026-12-16
related:
  - test-a-trained-model.md
  - ../../main-window/model-window.md
redirect_from:
  - ../../usage/feature_importance.md
---

**Tools > Evaluation > Feature Importance** measures how much each input
column matters to the active model: the model you trained in this session,
or a checkpoint loaded with **Load checkpoint...** (the same model Test and
inference use). Any model works, a layer stack or a graph with branches
(Split, Add, Concatenate).

The model is fed the way **Run Test** feeds it: every column it was trained
on, by name and in training order, scaled by its own Normalize (the values
measured on its training rows, or kept with its checkpoint). On the same rows,
the baseline score with **Accuracy** is the accuracy Run Test reports.

## Before you start

- Train the graph, or load a checkpoint with **Load checkpoint...** in the
  window. With no model the window says *Nothing to measure yet*.
- Load the data you want to measure on: a Data Input you applied. The table
  needs every column the model was trained on (extra columns are ignored).
- Keep the model's training data loaded: its columns tell the window which
  inputs the model reads.

## Steps

1. Open **Tools > Evaluation > Feature Importance**. The model card shows
   the active model and where it came from ("Trained this session - 9
   layers").
2. Under the data settings, pick:
   - **Dataset**: a loaded table, for example *Metric blobs - Data Input -
     480 rows - 9 cols*;
   - **Features**: the columns the model reads, in its training order, all
     picked at first ("8 of 8 scored"). The model always gets all of them;
     the picked ones are scored (shuffled or zeroed one at a time), the
     others keep each row's own values;
   - **Target column**: the label, suggested from the training run
     ("class"). Its values are read as the classes the model's outputs
     stand for: when it is the trained run's label, through that run's own
     numbering (text labels, and numbers it renumbered, such as 1 to 3
     trained as 0 to 2); otherwise texts in sorted order (all-number texts
     as numbers: 1, 2, 10) and numbers as they are. A row whose target is
     empty, or a class the trained run does not know, is left out of the
     analysis (the log says how many), not scored as a wrong prediction.
3. Pick the method (see the table that follows) and, for Permutation and
   Drop-Column, the **Scoring**: *Accuracy* for classification, *MSE* for
   regression. Accuracy counts the class Run Test gives each row (with the
   model's kept threshold). Permutation also has **Repeats**, a typed number
   from 1 to 50 (10 by default; more repeats, less variance).
4. Click **Compute importance**. It runs in the background. Changing the
   model, dataset, columns or settings discards the old ranking, even if
   the calculation is still running. Compute again for the new selection.
   **Weight-Based** reads the model's first layer and skips reading the
   target values. **Export** becomes available after a successful
   calculation for the current selection.
5. Read the result: the method and the baseline score (the model's score
   with nothing shuffled), then a **Chart** tab (one bar per scored feature,
   largest on top, scaled 0 to 1) and a **Ranking** tab. Rows with a missing
   input or target are left out, and the window says how many.
6. Optional: **Export** saves the ranking as CSV (rank, feature, importance
   and, for permutation, its standard deviation).

| Method | What it does | Models |
| --- | --- | --- |
| Permutation Importance | Shuffles one column at a time (**Repeats** times) and measures how much the score drops. | Any |
| Drop-Column Importance | Sets one column to zero at a time and measures the drop. | Any |
| Weight-Based | The mean absolute weight of each input in the first layer (the picked inputs are shown). | Layer stacks only |

For a graph with branches, Weight-Based stays off with the reason on
hover: its inputs feed several first layers, so there is no single first
layer to read.

## Example

The 17-node branching classifier
`examples/cyxgraph/branching/blobs_multibranch_classifier.cyxgraph`, trained 5
epochs on `examples/datasets/metric_blobs.csv`: Permutation Importance, 10
repeats, accuracy. Baseline 0.9771; ranking f3, f6, f1, f2, f5, f0, f4, f7.

## If something goes wrong

- **"The table has no column x2, which the model reads"**: the picked table
  lacks a column the model was trained on. Pick a table with all of them
  (the test rows of its training data, for example).
- **"The model's input columns are not known"**: the table the model was
  trained on is not loaded, so the window cannot tell which columns it reads
  or in which order. Apply its Data Input, then try again.
- **"This model keeps no Normalize values measured on its training rows"**:
  the model was trained with Normalize "From the training rows" before those
  values were kept. Train it again.

- **The result disappeared**: a result belongs to the model it was
  computed for. Training again or loading another checkpoint clears it.
- **Compute importance waits**: the model runs one job at a time. While
  Train, a test, **Model > Explain** or generation from this session's
  model is running, the window says which one and waits for you to run it
  again.

## Related

- [Test a trained model](test-a-trained-model.md)
- [The Model window](../../main-window/model-window.md): Explain shows which
  pixels made a prediction
- [Plot data](plotting.md): the **Feature importance** plot type draws
  importance tables from any source
