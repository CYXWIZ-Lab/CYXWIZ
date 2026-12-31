---
title: Combine predictions
description: Blend the risks or scores of several model steps into one column with the Combine Predictions node, by rank average inside groups or by a weighted mean.
type: how-to
area: training
audience: user
status: experimental
since: 1.0.8
owner: training
last_reviewed: 2026-12-27
related:
  - classic-cox-model.md
  - time-to-event.md
  - ../evaluation/test-results.md
  - ../deployment/run-a-table-model-without-the-engine.md
  - ../../reference/nodes/analytics/combine-predictions.md
---

Use this when several model steps each give a prediction for the same rows
(a Cox Model's risk, a tree model's score, a predicted time) and one blend
ranks the rows better than any of them alone. The **Combine Predictions**
node adds one column, the blend, in which a higher value means the event
sooner. It learns nothing: it only ranks and averages the columns it is
given.

For the models that make the columns, see
[Fit a classic Cox model](classic-cox-model.md) and
[boosted trees for a time to event](time-to-event.md#with-boosted-trees).

## Before you start

- A table with two or more number columns of predictions, each added by an
  earlier step (one column alone is allowed: its ranks are then the blend).
- To rank inside groups, a column whose values split the rows into the
  groups that are scored apart (a variant, a site, a region).

## Steps

1. Add a **Combine Predictions** node (Analytics) after the last model step,
   so that every prediction column is in its input table.
2. In **Properties**, set **Prediction columns** (`risk, score`), the columns
   to blend, comma-separated.
3. Optional: set **Lower means sooner** to those prediction columns in which
   a lower value means the event sooner, a predicted time say (`time_pred`).
   They are turned round (negated) before blending, so every column points
   the same way.
4. Optional: set **Weights**, one per prediction column in the same order
   (`2, 1`). They are scaled to sum to 1. Empty gives every column the same
   weight. A weight can be 0; all of them 0 is refused.
5. Optional: set **Rank inside each** to the group column (`variant`). Each
   column is then ranked inside each group value; empty ranks all the rows
   together.
6. **Combine by**:
   - **rank average** (the default): each column's rank, ties taking their
     average rank, divided by the number of rows with a value in that
     column (inside the group): a value from 0 to 1, as pandas'
     `rank(pct=True)` gives it. The blend is the weighted mean of these
     ranks, rounded to 12 decimals: different ranks can add up to the same
     sum (2 x 3 + 4 = 2 x 4 + 2), and such rows get the same value, a tie,
     instead of an order the last bit of the sums would decide. Use it when
     the columns are on different scales (a risk and a time), or when the
     score that matters is an order inside each group.
   - **mean**: the weighted mean of the columns as they are (turned round
     where lower means sooner), not rounded. Use it for predictions on one
     scale; the group column is not used.
7. Optional: set **Combined column**, the name of the new column
   (default `combined`).
8. Click **Execute Pipeline** (Studio bar, Data Pipeline mode). The node's
   outcome line reads, for example, *2 columns combined by rank average
   inside 2 groups of variant · 1,500 rows*, with *· 12 rows with no value*
   when some rows have no blend.

## Read the results

The output **Combined** is the input table, every column and row in the same
order, plus the blend as a 64-bit number column.

- A row has no blend when one of its prediction columns has no value (empty
  or NaN) or, ranking inside groups, when its group value is empty (no
  value, an empty text or NaN). A row
  with no value in a column takes no rank in it and is not counted in that
  column's group size.
- The blend is marked as a model output, as the columns of a model step are:
  a later model step with an empty **Feature columns** leaves it out, and the
  prediction columns the node read keep their marks.
- With rank average the blend is an order, not a probability or a time: a
  higher value means sooner, and 1 is reached only by a row that is alone at
  the top of every column in its group.
- With mean, a blend that is not a number (an infinite value against its
  opposite) is written as no value.

## If something goes wrong

**... is missing required parameter 'columns'**, **Prediction columns is
empty**: name at least one column in **Prediction columns**.

**... method 'x' is not supported**: **Combine by** is `rank_average` or
`mean`.

**Prediction columns: column 'x' is not in the table**, **is listed twice**,
**is not numeric**: name each column once, as the input table spells it; a
prediction column must be a number column.

**Lower means sooner: 'x' is not one of the prediction columns**: list there
only names that are also in **Prediction columns**.

**Weights: 3 weights for 2 prediction columns**, **is not a number**, **is
below 0**, **the weights sum to 0**, **are too large to add up**: give one
weight of 0 or more per prediction column, at least one above 0, or leave
**Weights** empty. Only the weights' shares count: `2, 1` and `200, 100`
blend the same.

**Rank inside each: column 'x' is not in the table**: name a column of the
input table, or leave the field empty.

**Combined column is empty**, **Combined column: 'x' is already a column of
the table**: give the blend a new name. Names are compared without regard to
case, so `Combined` clashes with `combined`.

**The table has a column named 'rowid'**: the step keeps the rows in their
order by that name. Rename the column in an earlier step (**Rename
Columns**).

## Limits

- The node learns nothing and keeps nothing: there is no Model output. A
  graph that scores new rows runs the node again on them.
- Rank average ranks the rows it is given; the same row can rank differently
  in a table with other rows. This holds for new rows scored on a computer
  without CyxWiz too: see
  [Run a table model without the Engine](../deployment/run-a-table-model-without-the-engine.md#what-to-expect).
- It ranks every row of a group, whatever part of a Data Split the row is
  in: a Test row's rank counts the Train and Validation rows of its group
  too. To rank one part alone, give the node a table that holds only those
  rows.
- The marks on the blend and on the other model columns hold for a result in
  memory. A result too large to stay in memory is kept on disk without them,
  and a later model step then counts the blend as a plain number column:
  name its features in that case.
- The node gives no score of its own. To score the blend, cross-validate a
  graph with no loss whose Data Split comes after the node: each fold fits
  the model steps behind the blend on its own training rows and is scored by
  the combined column (the C-index for risks; MAE, RMSE and R² for numbers
  blended by **mean**). See
  [A graph that fits a model step](../evaluation/cross-validation-and-learning-curves.md#a-graph-that-fits-a-model-step).

## Related

- [Cross-validation and learning curves](../evaluation/cross-validation-and-learning-curves.md)
- [Fit a classic Cox model](classic-cox-model.md)
- [Train a time-to-event model](time-to-event.md)
- [Read test results](../evaluation/test-results.md)
- [Run a table model without the Engine](../deployment/run-a-table-model-without-the-engine.md)
- [Combine Predictions node](../../reference/nodes/analytics/combine-predictions.md)
