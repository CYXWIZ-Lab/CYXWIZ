---
title: Fit a classic Cox model
description: Fit the Cox proportional hazards model on a time column and an event column with the Cox Model node, read its hazard ratios and p-values, and score other rows.
type: how-to
area: training
audience: user
status: experimental
since: 1.0.8
owner: training
last_reviewed: 2026-12-25
related:
  - time-to-event.md
  - ../data-studio/time-to-event.md
  - ../evaluation/test-results.md
  - ../../reference/nodes/categories/analytics.md
---

Use this for the honest baseline of a time-to-event table, or when you want
to read how each feature moves the risk. The **Cox Model** node fits the
classic Cox proportional hazards model (time to event, also called survival
analysis) in one step, with no training loop: each feature gets a
coefficient, a hazard ratio and a p-value, and each row gets a **risk**
(higher means the event is expected sooner). The same numbers come from
lifelines' `CoxPHFitter`.

For a network that learns its own features, see
[Train a time-to-event model](time-to-event.md); for boosted trees that
learn the same kind of risk, see
[With boosted trees](time-to-event.md#with-boosted-trees).

## Before you start

- A table with a **time** column (a number above 0), an **event** column
  (1 = the event happened, 0 = censored) and number columns as features.
- The example graph `examples/cyxgraph/time_to_event/time_to_event_cox_model.cyxgraph`
  on the made-up rows of that folder (run `make_data.py` there first).

## Steps

1. Add a **Cox Model** node (Analytics) after the **Data Input**, as any data
   step. With a **Data Split** after it, the node fits on the Split's Train
   rows and scores the Validation and Test rows too; without one, it fits on
   every row. With the Split's **Stratified** on, each part keeps the
   table's share of events by the Cox Model's **Event column** (the Data
   Input's own Event column when a data step makes the Cox Model's): by the
   Split's own Event column when it names one, and by the classes of the
   Split's own **Label Column** when it names one instead (a classifier
   after the Split reads that label). Rows with no event value are a
   group of their own in that split, so a **Row Filter** (*event IS NOT
   EMPTY*) or a **Missing Value** step after the Data Input can drop or fill
   them; the Cox Model refuses Train rows with no event.
2. In **Properties**, set **Time column** (`duration`) and **Event column**
   (`event`).
3. Optional: set **Feature columns** (`x1,x2,x3`). Empty uses every number
   column except the time, the event and the columns earlier model steps
   added (another model's prediction, class probabilities or risk); name
   them when the table has a numeric ID column. A column you name is read
   even when a model step added it.
4. Optional: set **Penalizer**. 0 is the plain Cox model. Try 0.01 to
   0.1 when features are collinear or one feature separates the events. The
   value means what lifelines' `penalizer` means: the fit subtracts rows x
   penalizer x 0.5 x the sum of the squared coefficients of the standardised
   features (with an **L1 share**, see
   [Set weak coefficients to 0](#set-weak-coefficients-to-0)).
5. Optional: set **Ties** to **breslow** to match the Cox Loss. **efron**
   (the default, as in lifelines and R) and **breslow** agree when no two
   events share a time.
6. Click **Execute Pipeline** (Studio bar, Data Pipeline mode). The node's
   outcome line reads, on the example, *Train C-index 0.732 (1,050 rows) ·
   validation 0.735 (225 rows) · test 0.727 (225 rows) · 5 iterations*.

## Read the results

| Output | Holds |
| --- | --- |
| **Predictions** | The input table plus the `risk` column: each row's log partial hazard, (x - mean of the fitted rows) . coefficients |
| **Model** | The fitted model: feed it to a **Classic Model Predictor** to score other rows. It is also saved in the project's artifacts (`.cyxclassic.json`), or at **Save model path** |
| **Coefficients** | One row per feature: `coefficient`, `hazard_ratio` (exp of the coefficient: the risk multiplied per unit of the feature), `standard_error`, `z`, `p_value` |

After the run, select the Cox Model node: **Properties > Last run** shows
the C-index of each part, the iterations, and **Open Coefficients table**,
which opens the coefficients in the Table Viewer. When the node's settings,
its inputs or the Data Split change after the run, the section dims and says
so: run the step again for current figures. In Data Studio, **Node
results** lists the node (hover it for the same summary) and, under it,
**Cox Model · Coefficients**.

The C-index is Harrell's, as for the Cox Loss: the share of comparable pairs
ordered right (0.5 is chance). With a Data Split in the graph, the Train rows
are the fitted rows; a graph without one fits every row and gives one
C-index.

To see how far one split's C-index can be trusted, cross-validate the graph:
each fold fits the Cox Model on its own training rows and is scored on the
rows it holds out. See
[A graph that fits a model step](../evaluation/cross-validation-and-learning-curves.md#a-graph-that-fits-a-model-step).

**Predictions** keeps every input column, the ID column included, so the
risks can be written out with the rows' IDs: see
[Publish a dataset](../data-studio/publish-a-dataset.md). A trained network's
test rows are written as `<id>,prediction` from **Results > Test**; see
[Read test results](../evaluation/test-results.md).

To score new rows on a computer without CyxWiz, export the graph as a folder:
see [Run a table model without the Engine](../deployment/run-a-table-model-without-the-engine.md).

## Set weak coefficients to 0

With many features, most of them weak, set **L1 share** (0 to 1, default 0)
together with a **Penalizer** above 0. The L1 share is the part of the
penalizer that is L1 (lasso); the rest stays L2. The fit then maximises the
log partial likelihood minus rows x penalizer x ((1 - L1 share) x 0.5 x the
sum of the squared coefficients + L1 share x the sum of the absolute
coefficients) of the standardised features: the elastic net, as lifelines
and scikit-learn compute it. **L1 share** 0 is the L2 fit of step 4,
unchanged; 1 is all L1.

The L1 part sets the coefficients of weak features to exactly 0, so the
model keeps only the features that carry the risk. Raise the **Penalizer**
for fewer features; a large enough one sets every coefficient to 0.

- **Coefficients** shows such a feature with coefficient 0 and hazard ratio 1,
  and no standard error, z or p-value.
- The outcome line says how many, out of the features the fit used, after
  the iterations: *... · 5 iterations · 1 of 3 coefficients is 0* (*2 of 3
  coefficients are 0* for more than one).
- Such a feature adds nothing to any row's risk, not even where a row has no
  value in it; the saved model and a **Classic Model Predictor** do the same.
- The standard errors, z and p-values of the other features are computed as
  if those features had been chosen beforehand: they do not count the choice
  the L1 part made.

lifelines' `CoxPHFitter(penalizer, l1_ratio)` is the reference this fit is
tested against (lifelines 0.30.3, fitted to a tight precision). lifelines
smooths the absolute value, so where the Cox Model gives a coefficient of
exactly 0, lifelines gives a value near 0 (about 1e-12); the other
coefficients, the standard errors and the log-likelihood are the same.

## If something goes wrong

**holds values other than 0 and 1**, **not a number above 0**, **with no value
or one that is not a number**, **holds no event (1)**: the same checks as for
the Cox Loss; see [Train a time-to-event model](time-to-event.md#if-something-goes-wrong).
With a Data Split, they name the Train rows.

**left out of the fit, one value in every row: 'flag' (coefficient 0)** (on
the outcome line and in the log): a feature with the same value in every
fitted row (the Train rows with a Data Split) carries nothing, so it is left
out: its coefficient is 0 (hazard ratio 1, no standard error, z or p-value in
**Coefficients**) and the others are the fit without it. It adds nothing to
any row's risk, not even where a scored row has no value in it, and the
saved model keeps it left out, so a **Classic Model Predictor** ignores its
values too. Remove it from **Feature columns** when it is constant
everywhere. In a cross-validation the note names the folds whose training
rows held one value of it.

**every feature (...) has the same value in every row, so nothing is left to
fit**: every feature is constant in the fitted rows. Give the model a feature
whose values differ.

**some features are collinear (one is a mix of others) or a feature separates
the events**: leave such features out, or raise **Penalizer**. With an
**L1 share** and a **Penalizer** above 0 the fit itself goes on; the message
then means that the features left with a coefficient other than 0 are
collinear: raise the **Penalizer** or leave one of them out.

**has ... rows with no value or one that is not a number; fill or drop them
first**: a feature has missing values. Fill or drop them with Data Studio's
missing-value steps.

**the column 'risk' is already in the table**: set another **Risk column**.

**did not converge in 100 iterations: a coefficient keeps growing...** (on
the outcome line and in the log): the fit is given, but its figures are not
final. Most often a feature separates the rows whose event happened from the
others (at every event, the row with the event has the highest value of those
still at risk), so no finite coefficient is best: raise the **Penalizer** or
leave the feature out. **stopped after N iterations: no step raised the
likelihood**: scale the features or raise the penalizer.

## Limits

- With an **L1 share** above 0 the standard errors, z and p-values do not
  count the choice of features the L1 part made (see
  [Set weak coefficients to 0](#set-weak-coefficients-to-0)).
- The features are read as 32-bit numbers, as every classic model node reads
  them: values within about 1 part in 16 million of each other count as
  equal. The time and the event are read in 64-bit.
- No strata: one baseline for every row.
- The C-index is reported for the fitted, Validation and Test rows; the node
  gives no survival curves. For curves, see
  [Compare time to event in Explore](../data-studio/time-to-event.md).
- An empty **Feature columns** leaves out the columns earlier model steps
  added because each such column carries a mark. A step between them that
  gives such a column another name (in an SQL query, say) makes a new
  column without the mark, and a result too large to stay in memory loses
  the marks; the column then counts as a plain number column: name the
  features in that case.

## Related

- [Train a time-to-event model](time-to-event.md)
- [Combine predictions](combine-predictions.md)
- [Compare time to event in Explore](../data-studio/time-to-event.md)
- [Read test results](../evaluation/test-results.md)
- [Analytics nodes](../../reference/nodes/categories/analytics.md)
