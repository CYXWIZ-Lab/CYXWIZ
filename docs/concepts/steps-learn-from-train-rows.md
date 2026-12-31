---
title: Steps learn from the Train rows
description: Why data steps in a training graph fit on the Train rows only, which steps still learn from every row, and how supplied Validation and Test inputs are prepared.
type: explanation
area: data-studio
audience: user
status: stable
since: 1.0.7
owner: data-studio
last_reviewed: 2026-12-27
related:
  - data-bigger-than-memory.md
  - disk-caches.md
  - ../user-guide/data-studio/split-images-and-audio.md
---

A step that learns from the data (a scaler's mean, an encoder's categories,
a vocabulary) must not see the Validation and Test rows, or their scores
read better than new data would: the rows leak into the model. In a
training graph with a Data Split, the Engine therefore fits each such step
on the Train rows and then applies it to every row, like scikit-learn's
`fit(X_train).transform(X)`.

## How the rows are marked

The pipeline run marks each Data Input row Train, Validation or Test by the
Data Split's rule (a hidden `__partition__` column), before the first step.
Training then reads the same marks, so the rows a step learned from are the
rows the model trains on.

The marks are not data: steps that pick columns themselves skip them,
Select Columns and Unpivot keep them with each row, and exports (Data Output,
Save Dataset, CSV / Parquet / JSON) leave them out.

A step can leave the marks out: a SQL step whose query names its own columns
(`SELECT a, b FROM input`), or a Group By, whose rows are new ones. A step
after it that learns then learns from every row, and the run says so in the
log:

> 'Scale' learns from every row, the Validation and Test rows too: 'Pick'
> before it left out the rows' Train, Validation and Test marks. Add
> __partition__ to the columns its query selects

`SELECT *` keeps them. In a SQL step with a column list, add
`__partition__`. For a Group By, prepare the table in a graph of its own,
save it, and read it with a Data Input.

Rows are not marked in:

- a graph without a Data Split;
- a time series;
- a Data Split with neither Shuffle nor Stratified and no supplied input
  (the rows keep their order);
- a table kept on disk (a warning says its steps learn from every row);
- a stratified split that cannot be made, a regression target that holds
  text say (it has no quantile bins). When a step after the Data Input
  learns from the Train rows, the run then stops and says why (*'rows'
  cannot be marked into Train, Validation and Test rows (...), and 'Scale'
  after it learns from the Train rows...*): fix that column in the data the
  Data Input reads, or turn the Split's Stratified off. A Split whose
  **Parts are made of** is Whole classes needs a class in every row; there
  the way out is to set it to Rows. With no such step the rows go on
  unmarked. In a graph that trains nothing, where only the model step names
  the column (neither the Data Split nor the Data Input does), the run goes
  on instead: the rows are marked without keeping shares, and a warning in
  the log says why.

An empty label (or a missing event in a time-to-event graph) does not stop
the split: the Data Input's rows without one are a group of their own, so a
Row Filter (*label IS NOT EMPTY*) or a Missing Value step after the Data
Input can drop or fill them, and the steps after it still learn from the
Train rows. Training refuses a label that is still missing when it reads
the rows.

## Steps that learn from the Train rows

- the scalers and the Quantile / Power transforms;
- Fill Missing (mean, median, most frequent);
- Target Encoder: the Validation and Test labels never reach the encoding;
  a category with no Train row gets the Train mean;
- PCA, Truncated SVD, Whitening and Linear Solve: their directions or x
  come from the Train rows (see
  [Linear algebra](../main-window/linear-algebra.md));
- TF-IDF and Count: a word seen only in Validation or Test rows is not a
  feature, and the IDF counts Train documents;
- the Text Tokenizer's vocabulary;
- the Outlier Detector's bounds, Portfolio Weights' means and covariance,
  and the Cox Model's fit;
- the Decision Tree, the Random Forest and Gradient Boosting: they fit on
  the Train rows and predict every row, and the outcome line gives the
  accuracy of each part, for example *Train accuracy 0.932 (1,050 rows) ·
  validation 0.884 (225 rows) · test 0.871 (225 rows) · 100 rounds*
  (Gradient Boosting with **Objective** Numbers gives the RMSE of each part:
  *Train RMSE 0.412 (1,050 rows) · validation 0.455 (225 rows) · test 0.461
  (225 rows) · 100 rounds*; with **Objective** Time to event, the C-index of
  each part).

Label and Ordinal Encoder number the categories of every row: no label is
learned. Changing the Split's shares, seed, label or Stratified prepares the
data again.

## Steps that still learn from every row

The clustering steps (K-Means, DBSCAN, Hierarchical, GMM), t-SNE and UMAP,
and the other classic models (Linear and Polynomial Regression, Naive Bayes,
KNN, Logistic Regression, the SVM classifier and regressor) cannot learn from
the Train rows only yet. Placed before a Data Split, they learn from the
Validation and Test rows too, and Compile warns (*CW-C-0206*):

> 'Groups (K-Means)' learns from every row before the Data Split, the
> Validation and Test rows too (it cannot learn from the Train rows only
> yet), so their scores read better than new data would

Training still runs; the Validation and Test scores are then optimistic.
Put such a step after the Data Split, or read its scores with that in mind.

## Training and test rows on separate branches

Without a Data Split, the training rows and the test rows can come in on
two Data Inputs, each with its own branch. The step that fits sits on the
training branch; a copy of it on the test branch applies the training rows'
values through a **State** link, like scikit-learn's
`scaler.fit(X_train)` then `scaler.transform(X_test)`:

```mermaid
flowchart LR
  A[Training rows] --> B[Standard Scaler<br/>Fit + Transform] --> C[SVM Classifier]
  D[Test rows] --> E[Standard Scaler<br/>Transform Only] --> F[Classic Model Predictor]
  B -- State --> E
  C -- Model --> F
```

- Every step that fits (the scalers, Quantile and Power, Missing Value,
  PCA, Truncated SVD, Whitening, Count and TF-IDF) has a **State** output in
  **Mode** *Fit + Transform*. It saves its values in the project's
  artifacts folder at each run (`preprocessing/<run>/`); the State output
  carries them. The run picks that file itself: a **State file** typed in
  *Fit + Transform* by an older graph is no longer used.
- Each step keeps only its latest values file. When a refit saves new
  values, the file they replace is deleted (with its run folder once it is
  empty), unless a *Transform Only* step in the open graph names it as its
  **State file** (even when the run covers only part of the graph, as
  **Run step** does) or an open Plot still reads it. Files from earlier sessions stay. To keep
  values for another project, copy the file out of the artifacts folder.
- In *Transform Only* the step has a **State** input instead. A linked State
  wins and the **State file** field hides; unlinked, the step reads a
  `.cyxstate.json` file saved by another project or an earlier run. With
  neither it is not ready: "Transform Only needs fitted values. Link a
  State, or pick a state file."
- The step on the test branch runs after the one it takes its State from,
  and never fits. A refit (other training rows) saves new values, and the
  copy applies them at the same run.
- A State link joins two steps of the same kind. The canvas refuses rows on
  a State pin and a State from another kind of step, and says why ("State
  takes the fitted values of a Standard Scaler, not rows. Link the State
  output of the Standard Scaler that fits on the training rows."). A graph
  file that holds such a link fails at Compile with the same words.
- **Properties > Fitted state** shows where the values come from: the node
  linked (**From**), the rows and columns they were fitted on, and, on the
  fitting step, the steps that use them (**Used by**).

The example `examples/cyxgraph/decision_boundary/decision_boundary.cyxgraph`
scales customer measures this way before an SVM.

## Supplied Validation and Test inputs

A Data Input on the Split's Validation or Test pin goes through the same
steps. Its rows join the training input's rows (Validation, then Test)
before the first step, so each step learns from the Train rows and
transforms the supplied rows with what it learned; training then reads them
from the prepared table. The log says so: "the Validation input's 48 rows
join 'ds_datainput_1'", "Training reads the supplied Validation rows from
'ds_operator_StandardScaler_5'".

- The supplied rows take the training input's columns by name; extra
  columns are left out, a supplied label column with another name stands
  for the training label, and numbers of different widths are widened
  alike.
- A supplied input without one of the training input's columns stops the
  run ("Validation input has no column 'a' (it needs the training input's
  columns)").
- A step between a supplied input and the Split is refused at compile.
- Its rows are prepared with the training rows, so the check for rows
  shared between Train and the supplied input does not run for it.

Limits: a supplied input kept on disk is read as it is, without the steps (a
warning says so), and so are the supplied inputs when the Training branch
has more than one Data Input (a Join).

## Related

- [Data bigger than memory](data-bigger-than-memory.md)
- [Disk caches](disk-caches.md)
- [Split images and audio](../user-guide/data-studio/split-images-and-audio.md)
