---
title: Train a time-to-event model
description: Rank rows by how soon an event comes, from a time column and an event column, with the Cox Loss and the C-index.
type: how-to
area: training
audience: user
status: experimental
since: 1.0.8
owner: training
last_reviewed: 2026-12-31
related:
  - classic-cox-model.md
  - combine-predictions.md
  - ../data-studio/time-to-event.md
  - losses-and-optimizers.md
  - labels-and-targets.md
  - checkpoints-and-early-stopping.md
  - ../deployment/run-a-table-model-without-the-engine.md
  - ../../reference/nodes/categories/training.md
  - ../../reference/nodes/analytics/gradient-boosting.md
---

Use this when each row of a table says how long it was followed and whether
an event happened in that time: a machine until it failed, a customer until
they left, a loan until it was repaid. This is time to event, also called
survival analysis. Rows where the event has not happened yet are
**censored**: their time is only how long they were followed. A plain
regression on the time would treat those times as event times; the Cox Loss
uses them as "no event up to this time".

The model gives each row one number, its **log risk**: higher means the event
is expected sooner. Training ranks the rows; the Training Dashboard and
**Run Test** score the ranking with Harrell's **C-index**.

## Before you start

- A table with a **time** column (a number above 0) and an **event** column
  (1 = the event happened, 0 = censored). Map other codes to 0 and 1 first,
  with a **Map Values** or **SQL** step.
- The runnable example in `examples/cyxgraph/time_to_event/`: 1,500 made-up
  rows (`id`, `x1`, `x2`, `x3`, `duration`, `event`, `group`, `variant`) and
  a graph, with the figures to expect in its README.

## Steps

1. On the **Data Input** node, open the settings and the **Columns** tab.
   Select the type of the time (`duration`) and choose **Label** under it.
2. Select the type of the event (`event`) and choose **Event**. The page checks
   the loaded table and shows, for example, *919 events · 581 censored (39%) · time 0.1
   to 219.7*, or which values are not 0 or 1.
3. Build the model so its last layer is a **Dense** with **Units** 1 and no
   activation after it: that value is the log risk.
4. Add a **Cox Loss** node (Training). Link the last layer to **Predictions**
   and the Data Loader's labels to **Targets**, then the loss to the
   optimizer.
5. On the **Data Loader**, set **Batch size** large: the whole training set
   for a few thousand rows. Each row is compared only with the rows of its
   own batch.
6. Optional: on the **Cox Loss**, set **Strata column** to a column such as a
   site, region or cohort. The C-index is then scored inside each group and
   averaged; the loss is unchanged.
7. Click **Train**. The Training Dashboard shows **Validation C-index**
   (with its best epoch), **Validation loss**, **Train C-index** and
   **Batches with no event**, and the C-index curves.
8. Click **Run Test**: the headline reads **Test C-index**, with each
   stratum's value when the loss has a strata column.
9. Optional: in **Results > Test > Export predictions**, pick the **ID
   column** and click **Export CSV...** for one `<id>,prediction` line per
   test row, the prediction being the risk.

To look at the table first (Kaplan-Meier curves by group, the log-rank test),
see [Compare time to event in Explore](../data-studio/time-to-event.md). For the
classic baseline with hazard ratios, see
[Fit a classic Cox model](classic-cox-model.md). For boosted trees instead of
a network, see [With boosted trees](#with-boosted-trees).

The graph's **Data Split** can set its own **Event column** (and Label
column) when a step before the split makes or renames them.

## What the C-index means

The C-index is the share of comparable pairs of rows the model orders right.
A pair is comparable when the row with the earlier time had the event; it is
ordered right when that row has the higher risk. 0.5 is chance and 1 a
perfect ranking; equal risks count a half. The Engine computes it as
lifelines' `concordance_index(time, -risk, event)` does.

The best epoch, the best checkpoint and early stopping follow the highest
validation C-index, not the lowest loss. Runs with any other loss keep
choosing by loss. With best checkpoint saving enabled, the best epoch
shown on the dashboard changes only when the checkpoint is saved. If a
write fails, the current epoch's validation C-index still appears. The
previous saved best remains available for restore.

## The Cox Loss

The negative Cox partial log-likelihood, with Breslow's approximation for
tied times, as lifelines and PyTorch references use. For each event row, the
loss compares its log risk with the log of the summed risks of every row of
the batch still followed at that time. The loss is the mean over the batch's
events. A batch with no event adds nothing to the loss or its gradient; the
dashboard counts such batches.

## With boosted trees

The **Gradient Boosting** node learns the same ranking with trees, as one step
of the data pipeline: no layers, no batches and no training loop. Every round
adds one small tree fitted to the Cox partial likelihood of all the rows it
learns from (Breslow ties, the loss xgboost calls `survival:cox`).

1. Add a **Gradient Boosting** node (Analytics) after the **Data Input**. With
   a **Data Split** after it, it learns from the Split's Train rows and gives
   the Validation and Test rows their risk too; without one, it learns from
   every row.
2. In **Properties**, set **Objective** to **time to event**. **Target
   column** becomes **Time column**, **Prediction column** becomes **Risk
   column**, and **Event column** and **Min leaf weight** appear.
3. Set **Time column** (`duration`), **Event column** (`event`) and, when the
   table has an ID column, **Feature columns** (`x1,x2,x3`). Empty uses every
   number column except the time, the event and the columns earlier model
   steps added.
4. Click **Execute Pipeline** (Studio bar, Data Pipeline mode). The outcome
   line gives the C-index of each part and the number of rounds, in the form
   *Train C-index ... (1,050 rows) · validation ... (225 rows) · test ...
   (225 rows) · 100 rounds*.

The risk column holds each row's log risk, as the Cox Loss and the Cox Model
give it: higher means the event is expected sooner. Only the order and the
differences of the risks have a meaning, not their level.

In a graph with no loss, the Data Split's **Stratified** gives each part the
table's share of events by the node's **Event column**, and the graph can be
cross-validated: each fold fits the trees on its own training rows and is
scored by the C-index of the rows it holds out. See
[A graph that fits a model step](../evaluation/cross-validation-and-learning-curves.md#a-graph-that-fits-a-model-step).
To score new rows on a computer without CyxWiz, export the graph as a folder:
see [Run a table model without the Engine](../deployment/run-a-table-model-without-the-engine.md).

**Min leaf weight** is 1 because, with this loss, a row does not weigh 1. Its
weight says how much its own risk counts at the events up to its time, and it
is close to 0 for a row whose event came early, when nearly every other row
was still followed. A leaf's value is divided by the leaf's weight, so a leaf
that holds such a row alone would give it a risk far from every other row's.
At 1 (xgboost's default too) a leaf needs enough weight for its value to mean
something. A very small value, with **L2 on leaves** 0, lets such leaves in:
the risks of a few rows run off, and the run can stop with *the scores ran
away in round ...*.

## If something goes wrong

**needs an event column: set the Event column beside the Label column**: the
graph has a Cox Loss and the Data Input has no event column. Set it (step 2).

**holds values other than 0 and 1**: the event column has other codes. Map
them with a Map Values or SQL step before the Data Split.

**with no value or one that is not a number**: some rows have no time or no
event (an empty cell, a Parquet null). Fill or drop those rows with Data
Studio's missing-value steps before the Data Split. A time column that holds
dates or timestamps is refused too: give the time as a number (a duration).

**not a number above 0**: some times are 0 or negative. Filter or fix those
rows first.

**holds no event (1)**: every row (or every training row) is censored,
so there is nothing to learn from. Check the event column and the split.
Training checks every training row before the first batch, whatever made
the columns (a file, a Parquet file, a pipeline step), so it stops at once.

**log risk(s) that are not a finite number**: the model's outputs became NaN
or infinite, so training stopped. Lower the learning rate or normalize the
inputs.

**reads one value per row from the model**: the last layer has more than one
unit. Set its **Units** to 1.

**trains alone**: a Cox Loss cannot share a graph with another loss.

**the scores ran away in round ...**: a risk of a **Gradient Boosting** node
is no longer a finite number, so the run stopped and saved no model. Raise
**Min leaf weight** (1 is the default) or **L2 on leaves**, or lower
**Learning rate**.

**the risk column 'prediction' is already in the table**: an earlier step
added a column of that name. Give the **Gradient Boosting** node another
**Risk column**.

**needs a table**: the Data Input holds images, audio clips, recordings or token
sequences. Time-to-event training reads one time and one event per row of a
table: put them in a table (CSV, JSON Lines, Parquet or a pipeline's output, a
text vectorizer's columns included) with the features as its other columns.

## Limits

- Risk sets are the batch: a small batch compares each row with few others.
- Cox loss values depend on the size of the batch's risk sets, so compare losses
  only between runs with the same batch size; compare models by their C-index.
- The Cox Loss reads times as 32-bit numbers: times within about 1 part in
  16 million of each other (timestamps in seconds, for example) count as tied
  in the loss. Give such times as durations from a start. The C-index reads
  the times from the table in 64-bit.
- The strata column scores the C-index only; the loss has no strata.
- When a run resumes in the middle of an epoch, that epoch's **Train
  C-index** covers only the rows trained after the resume; its loss covers the
  whole epoch, and the Validation C-index, which chooses the best epoch, every
  validation row.
- Cross-validation scores each fold by its C-index (see
  [Cross-validation and learning curves](../evaluation/cross-validation-and-learning-curves.md));
  the learning curve does not report a C-index yet and refuses a
  time-to-event graph.
- The Data Split's **Stratified** gives Train, Validation and Test the
  table's share of events (it stratifies by the event column). Rows with no
  event value are a group of their own, so a step after the Data Input can
  drop or fill them.
- Code export writes the model with `criterion = None` and a note: write the
  Cox loss there.
- Sparse text features and group (round) training are not supported with the
  Cox Loss.

## Related

- [Fit a classic Cox model](classic-cox-model.md)
- [Combine predictions](combine-predictions.md)
- [Compare time to event in Explore](../data-studio/time-to-event.md)
- [Losses and optimizers](losses-and-optimizers.md)
- [How training reads the label](labels-and-targets.md)
- [Checkpoints, early stopping and resume](checkpoints-and-early-stopping.md)
- [Run a table model without the Engine](../deployment/run-a-table-model-without-the-engine.md)
- [Training nodes](../../reference/nodes/categories/training.md)
- [Gradient Boosting node](../../reference/nodes/analytics/gradient-boosting.md)
