---
title: Read test results
description: Data Studio's Results job and its Test view, section by section, and how to keep a test as a node.
type: reference
area: evaluation
audience: user
status: experimental
since: 1.0.7
owner: evaluation
last_reviewed: 2027-01-01
related:
  - test-a-trained-model.md
  - threshold-and-calibration.md
  - cross-validation-and-learning-curves.md
  - ../../main-window/model-window.md
redirect_from: []
---

A model's results live next to its data, in Data Studio's **Results** job.
After a test, Data Studio opens **Results > Test** by itself; **Train >
Test > View Test Results** opens it later. The **Tools > Evaluation** items
(Confusion Matrix, ROC Curve / AUC, Precision-Recall Curve) open the same
view.

## The Results job

Results has four views: **Test**, **Cross-validation**, **Learning curve**
and **Generations**. The job's line counts what there is to show (*test: 72
rows · 2 preview runs*, and any evaluation nodes in the graph).
Cross-validation and Learning curve are described in
[Cross-validation and learning curves](cross-validation-and-learning-curves.md).

## What the Test view shows

**Showing** picks the test:

| Choice | What it shows |
| --- | --- |
| **Latest test** | The last **Train > Test** run. Its rows are the `test_predictions` table. |
| **Kept: *name*** | A test kept with **Keep as node...**, stored in the project's `results/tests` folder. |
| **A table...** | Any table read as a test. Pick the table, **Classes** or **Numbers**, the **True** and **Predicted** columns and, for the curves, the **Scores**: one `score_<class>` column per class, or one column for two classes (then say whose score it is). Columns named like `label`, `prediction` or `score_<class>` are picked for you. Rows missing a value are left out and counted. |

A model scored in a script, or an imported CSV of predictions, gets every
section through **A table...**.

When **True** and **Predicted** are both integer columns, **Classes** keeps
the full integer labels in numeric order, including adjacent 64-bit IDs.
For two classes, choose which class the single score represents. A missing
label or a missing or nonfinite score excludes that row. The remaining
rows keep their original row numbers.

**Numbers** skips pairs with a missing or nonfinite value. It rounds each
retained value to Float32 before computing errors, as in a test run.
Reading a saved prediction table separately uses its stored precision.

Clearing the table, **True** or **Predicted** hides the previous report.
If a table is replaced under the same name, check the new column guesses
and reselect any custom mapping.

The header shows the headline figure (accuracy for classification, 1-NN
accuracy for metric learning, MAE for regression, token accuracy for
sequence models), whose weights were tested (after a run, the best validation
checkpoint with its epoch, or the final state), how many rows of which
dataset and how long it took, and the other figures as chips (loss, macro and weighted F1, AUC; RMSE and R² for
numbers). A table read as a test has no loss or time, so they are not
shown.

For **Preference Loss (DPO)**, the report shows the pair loss and number
of pairs. **Margin** measures how much the chosen answer gained against
the rejected answer relative to the frozen reference, averaged over pairs.
**Reward accuracy** counts the fraction of pairs with a positive margin.
For example, if the chosen answer trailed by three log probability units
and now trails by one, its margin is +2. It counts as a gain even though
the rejected answer still has a higher score. See
[Preference tuning (DPO)](../training/fine-tune-language-models.md#preference-tuning-dpo).

A model that [takes noise out of recordings](../training/remove-noise.md)
shows its **SI-SDR gain** in dB, with **Before the model** and **After the
model** beside it. No predictions are kept: they are whole sounds.

A model that learned [matching pairs](../training/recall-of-matching-pairs.md)
shows its **Mean recall**, then a table of recall@1, @5 and @10 from each side to the
other with what luck gives, the rows they are over, and the **Scale** (and **Bias**)
the model learned.

## Sections

| Section | What it shows |
| --- | --- |
| Overview | Macro precision, recall and F1, weighted F1; the best and worst class and classes never predicted. A regression adds its **Bias**: the mean of predicted minus true (positive: predicts high). |
| Confusion matrix | Counts, or the share of each true class; the largest confusion. A cell's tooltip says *x of y (z%)*. |
| Classes | Precision, recall, F1, found, false alarms and support per class; filter and sort. |
| Errors | How many rows are wrong and the commonest mistake, the mistakes by pair (true -> predicted, with counts), the most confident ones first, with their images for an image model. A model that learns rows of numbers or pictures has its own [Errors](#errors-of-rows-and-pictures): every row by its error, beside what the model gave back. |
| Curves | ROC and precision-recall (one line per class against the rest for three or more classes), AUC and AP. The precision-recall curve is drawn as steps, so its area is AP; a ring marks the threshold. |
| Threshold | The decision rule; see [Choose a threshold and calibrate](threshold-and-calibration.md). |
| Calibration | Whether the model's confidence can be taken at its word; see the same page. |
| Plots | Regression only: predicted vs actual, residuals vs predicted, residual histogram. |
| Predictions | Every row with its dataset row (an image test: its file, the full path on hover), or the mistakes, most confident first (regression: the largest errors first). A model that learns rows of numbers or pictures has a **Row error** for each: the root of the row's mean squared difference. |
| By column value | The error by the values (or ranges) of a column of the tested table. |
| Comparison | The latest test beside the one before (**Train > Test > Compare Test Results...**), with the change of a percentage in points: 90 % to 92 % is 2 points. Shown for the latest test only. |

Metric-learning tests have no Errors, Curves or Calibration sections.
Class names come from the data, for every kind of data Run Test reads: a
text label column's classes (in memory, on disk, or a supplied Test
dataset), numbers that were numbered from 0 (`1`, `2`, `3`), a sparse
feature set's label names, image classes (with the names typed on the Data
Input) and audio class folders. A Text Tokenizer's label keeps the names of
its label column, so a sentiment model shows *Anxiety*, *Normal*,
*Depression* instead of class numbers.

The figures at a threshold are read off the class's ROC curve, which holds
the true and false positives at every distinct score, so moving the
threshold makes no new pass over the rows. They match scikit-learn.

### Errors

The summary reads, for example, "20 of the 1,007 test rows are wrong (98.01
% right). The commonest mistake is a Class 6 read as Class 5 (3 rows)".

- **Explain the first in the Model window**, and the **Explain** link under
  each mistake, open it in **Model > Explain** (see
  [The Model window](../../main-window/model-window.md#explain)).
- **Save the wrong rows as a table** keeps them as a dataset.

### Errors of rows and pictures

A model that [learns to give its own input back](../training/learn-the-input-itself.md)
has an error for each test row: the root of the row's mean squared difference, in the
scale the loss saw. **Errors**, between Plots and Predictions, shows the rows by it.

- **How many rows have which error** counts the rows in bars, from 0 to the largest
  error. The bars above the limit have the accent colour; hover one for its range and
  its rows.
- **Error above** is the limit. It starts at the error that 5 % of the rows are above.
  Type another one: the count beside it and the bars follow.
- **Save the *n* rows as a table** keeps the rows above the limit as the session table
  `test_largest_errors`, the largest error first.
- **Largest errors first** and **Smallest first** order the rows, a page at a time. Rows
  are counted from 1, as in Predictions. The arrow keys move from row to row, Page Up
  and Page Down from page to page. A row whose error is *not a number* comes last in
  both orders.

Select a row to see it on the right, with how many rows are further off:

| The model learns | You see |
| --- | --- |
| Pictures | The row, what the model gave back and where they differ. The pictures have the size and the values the model saw, with Normalize taken back. The difference is the mean over the channels, from 0 (none) to 1 (all of a picture's range), with the same colours for every picture, so you can compare two of them. |
| Numbers | Every column with the row's value and the model's, in the table's own units, and a bar for how far off it is, the furthest first. After a Normalize of each column a bar is in usual spreads of the column: half of the field is 1.5 of them. Otherwise the longest bar is the row's largest difference. Of a row with more than 128 numbers, the 128 furthest off are listed. |

**Show in the table** opens Predictions at the row. **Save the pictures...** writes the
three pictures side by side as one PNG file.

The test does not keep pictures, rows of more than 128 numbers, or more than 20 million
values in all. When you open a page of them, the Engine reads its rows again and runs them through the model that was tested. So:

- the model of the test must still be the one in use. After another training run, or
  after you load a checkpoint, the tab asks you to run the test again;
- while Train, a test or Explain uses the model, the page waits for it;
- a row that no longer gives the error of the test is named, and its picture is not
  shown: its data changed since.

A kept test, or a table read as a test, has the errors without the pictures.

## The buttons under the view

| Button | Does |
| --- | --- |
| **Export CSV...**, **Export JSON...** | Save what is shown: the metrics, every class with its name, the confusion matrix, each prediction with its dataset row, a regression's rows, a time-to-event model's C-index and each row's risk, a model's equal error rate, threshold and detection cost, a model's recalls and their chance, the tested table's name. JSON adds the curves and the quick-test flag. The save dialog starts in the project's `exports` folder. |
| **Keep as node...** | Keeps the latest test for later (next section). |
| **Clear** | Asks first, then forgets the latest test and the one before. Kept tests stay. |
| **Decision boundary** | Opens the Model window on Decision boundary: the trained network's classes over two of its input columns, this test's rows on top (classifiers; see [The Model window](../../main-window/model-window.md#decision-boundary)). |
| **Run test again** | Tests the current graph's trained model again. |

## Export predictions with an ID

The **Export predictions** tab writes one `<id>,prediction` line per test row,
for any model: the file a scoring site or another tool reads.

1. In **Results > Test**, open **Export predictions**.
2. Check **ID column**: it starts on the tested table's column with the ID
   role (set in Data Studio's **Profile**), else on one named `id` or ending
   in `_id`. **(dataset row)** writes each row's number in the table, from 1.
   What you pick stays for the next tests of the same tested table, while it
   has that column. Another table starts on its own ID column, and so does
   another project.
3. For a classifier, pick **Prediction**: **Class** (the predicted class, by
   name) or **Probability** (P(class 1) for two classes, one column per class
   for more).
4. Check the first lines in the preview, then click **Export CSV...**.

| Model | The prediction |
| --- | --- |
| Time to event (Cox Loss) | The risk: the model's log risk, higher = the event expected sooner |
| Regression | The predicted value; with several targets, `prediction_1`, `prediction_2`, ... |
| Classifier | The class, or the probabilities |

The tested table must be loaded to read its ID column; the list fills when it
is. An ID column with empty values is counted under the preview and the
export is refused (a line with no ID cannot be matched to its row): fill the
column, or pick another ID column or **(dataset row)**. Integer IDs are
written exactly, however long. The tab says why it cannot export when the test
kept no per-row results (a graph that learns classes from several inputs, a
regression too large to keep) or did not record each row's table row, and when a
classifier's probabilities were not kept. A time-to-event model's risks come
from its C-index pass, so they export from a graph that reads several inputs
too.

## The test_predictions table

`test_predictions` has a `row_id` column (each test row's row in the tested
table, counted from 0; for an image test, its row in the dataset's index
table) and, for an image test, a `file` column after it. Its metadata keeps
the tested table's name, the class names, the loss and the time, so the
results join back to the data and a copy read back later gives the whole
run.

Reading a saved table preserves signed 64-bit row IDs, including values
above 2⁵³. For regression, Results calculates errors in double precision
before rounding the displayed values. A missing target or prediction
excludes that pair from MAE and RMSE.

A model that learns rows of numbers or pictures, such as [its own
input](../training/learn-the-input-itself.md), adds a `row_error` column: the
root of each row's mean squared difference. Rows of more than 128 values, and
pictures, keep that column alone, without their true and predicted values.

## Keep a test as a node

Testing again replaces `test_predictions`; a kept test stays.

1. In **Results > Test**, with **Latest test** showing, click **Keep as
   node...**.
2. Type a name (the graph's name and *test* to start with) and click
   **Keep**.

The Engine then:

- saves the test's rows once as
  `results/tests/<name>_<date>_<time>.parquet` in the project (an existing
  file is never replaced), with its tested table, class names, loss, time
  and the name it was kept under;
- adds a **Data Input** reading that file and a **Test Evaluation** node
  after it, in free space on the canvas (Ctrl+Z removes them; the file
  stays). **Showing** then lists it under *Kept*.

### The Test Evaluation node

The **Test Evaluation** node (Analytics) reads any test's per-row table (a
kept test, or `test_predictions` itself) and gives the Test view's figures
as four tables:

| Output | Columns |
| --- | --- |
| Metrics | `metric`, `value`: accuracy, macro precision, recall and F1, weighted F1, AUC, loss, rows (regression: MAE, RMSE, bias, loss, rows) |
| Confusion | `true`, `predicted`, `count` (a classifier) |
| Per class | `class`, `rows`, `precision`, `recall`, `f1` (a classifier) |
| Worst rows | `dataset_row` (counted from 1), `true`, `predicted`, `confidence`: the most confident mistakes; regression: `error`, the largest errors first |

*Worst rows* keeps 20 rows (Properties: **worst_rows**). A table that is
not a test's is refused (*not a test's predictions*).

## Generations

The generation previews a language model's training writes (set on the
Data Loader's **Generation** tab). **Run** lists every run of the project
that wrote previews, newest first. Under it is the same Generations view as
the Training Dashboard's: the latest pass with one card per prompt, two
passes compared, or one prompt over time. When there is no test yet but
there are preview runs, Results opens on Generations. See
[Generation previews](../training/generation-previews.md).

## Related

- [Test a trained model](test-a-trained-model.md)
- [Choose a threshold and calibrate](threshold-and-calibration.md)
- [Cross-validation and learning curves](cross-validation-and-learning-curves.md)
- [The Model window](../../main-window/model-window.md)
