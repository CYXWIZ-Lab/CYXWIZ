---
title: Data Split and Data Loader dialogs
description: The dialogs that cut the data into train, validation and test parts and set how training reads it in batches.
type: reference
area: graph-editor
audience: user
status: stable
since: 1.0.7
owner: graph-editor
last_reviewed: 2026-12-10
related:
  - node-dialogs.md
  - ../user-guide/training/checkpoints-and-early-stopping.md
  - ../user-guide/training/generation-previews.md
redirect_from: []
---

The **Data Split** and **Data Loader** nodes sit between the data and the
model: the split decides which rows train, validate and test the model, the
loader how training reads them. The buttons every dialog shares are in
[Node dialogs](node-dialogs.md).

## Data Split

| Part | What it shows or sets |
| --- | --- |
| The bar | The three parts with their rows from the graph's data (*train 80% about 42,145, val 5,268, test 5,268*) |
| **Train**, **Validation**, **Test** | The three shares and their sum; Apply scales them to 1.00 |
| **Shuffle** | On (default): the rows are shuffled before they are cut into the three parts. Off: they are cut in file order (Train first, then Validation, then Test); a time series is always cut in time order. The Data Loader's Shuffle only orders each epoch's batches and never moves a row from one part to another |
| **Seed** | The shuffled order the parts are cut from: the same seed gives the same parts |
| **Stratified: keep each class's share in every part** | Keeps each class's share in every part. With a regression loss (MSE, L1, Smooth L1, Huber) it keeps the share of each quantile bin of the target instead: the training rows' targets are sorted and cut into 10 bins of equal rows (one bin per 10 rows under 100 rows; over 1,000,000 rows the bin edges come from every n-th row, at most 1,000,000), and each bin is split on its own |
| *From the graph* | The dataset and its samples, with **Refresh from graph** |
| **Details** | The resolved manifest: origins, schemas, policy, source ids, leakage checks |

A table in memory and the same table on disk give the same parts. A graph
without a Data Split is split by the same rule at 80 / 10 / 10 with seed 42,
shuffled. A split that cannot be made (a stratified split over a label with
empty cells, for example) stops the run with the reason.

An old graph using Data Boundary v1 shows a caution and **Migrate graph to
Dataset v2**. The split the model trained with is kept with the model and
its checkpoints, so a test reads the part it never saw; see
[Test a trained model](../user-guide/evaluation/test-a-trained-model.md).

## Data Loader

The Data Loader is the one place batching is set. Six tabs:

| Tab | What it sets |
| --- | --- |
| **Training** | Epochs, validate every, batch size (with about how many batches an epoch has), seed, model seed, shuffle, drop the last short batch |
| **Batches** | Gradient accumulation, prefetch |
| **Balance** | Class balancing for training batches: mode, target per class, seed |
| **Checkpoints** | Best validation checkpoint, early stop patience, checkpoint folder, keep resume checkpoints, start from an earlier checkpoint; see [Checkpoints, early stopping and resume](../user-guide/training/checkpoints-and-early-stopping.md) |
| **Generation** | Samples a language model writes during training: prompts, chat template, stop texts, decoding, when; see [Generation previews](../user-guide/training/generation-previews.md) |
| **Advanced** | Worker threads, pin memory, report interval |

With gradient accumulation set to N, the optimizer takes a step after every
N batches, and once more at the end of each epoch for the batches left over,
so an epoch's gradients never reach the next epoch's first step.

**Report every** (Advanced) is how many batches pass between the training
loss and metrics the dashboard and the log show; 0 reports the first and the
last batch of each epoch only. Between reports the loss, accuracy, MAE and
RMSE are summed on the device, so training does not wait for them batch by
batch; validation and the final test read their sums once, at the end of the
pass. A loss that becomes NaN or infinite stops the run at the next report
(or the epoch's end), and the error names the batches since the report
before it; with **Report every** set to 1 it names the batch. The run's trace
(the Studio Debugger's training events) keeps a full event for each stage of
a report batch; every other batch adds only its stage times to the totals.
The **Health** gradient sizes are taken at the same points.

### What Compile checks

Compile holds the Data Loader's settings against the data and the graph, and
says on the node what to change:

| Setting | An error stops the run | Said, and the run trains |
| --- | --- | --- |
| **Weight column** | The table has no such column, or it is not a number column | It is an input of the model too; or a step before the Data Split still has to make it |
| **Rows per class** | The rows have no classes (a regression, a series, sounds as targets) | |
| **Balance training classes** | | The rows have no classes: it does nothing |
| **Views of a row** above 1 | Nothing in the graph changes a row at random, so the copies would be equal | Only a Dropout in the model makes them different |
| **Similar lengths together**, **Count by: Length** | | Every row has the same size: they change nothing |
| **Rows to use** | | The run is a try: [its scores are not the model's](training-dashboard.md#a-run-on-part-of-the-rows) |
| **Stop after minutes** | | The optimizer has a learning rate schedule, which cannot end with the minutes |

Two settings that cannot both hold, and a value that is not one, are refused by
name.

## Related

- [Node dialogs](node-dialogs.md)
- [Checkpoints, early stopping and resume](../user-guide/training/checkpoints-and-early-stopping.md)
- [Losses, optimizers and class imbalance](../user-guide/training/losses-and-optimizers.md)
