---
title: Data Split and Data Loader dialogs
description: The dialogs that cut the data into train, validation and test parts and set how training reads it in batches.
type: reference
area: graph-editor
audience: user
status: stable
since: 1.0.7
owner: graph-editor
last_reviewed: 2026-12-31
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

**Prefetch** (Batches) is how many batches are made ahead of the one being
trained on, on a thread of their own. **Worker threads** (Advanced) depends on
the data:

| Data | Worker threads | Prefetch |
| --- | --- | --- |
| Tables | How many threads convert the rows of a batch | Works at any number of worker threads |
| Images, audio, recordings with their text | How many threads decode the files when they are prepared, once; 0 takes every CPU core | Works from 1 worker thread on |

Neither changes which rows a batch holds, nor their order.

## Related

- [Node dialogs](node-dialogs.md)
- [Checkpoints, early stopping and resume](../user-guide/training/checkpoints-and-early-stopping.md)
- [Losses, optimizers and class imbalance](../user-guide/training/losses-and-optimizers.md)
