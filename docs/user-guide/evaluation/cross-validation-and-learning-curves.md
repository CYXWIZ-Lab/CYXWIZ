---
title: Cross-validation and learning curves
description: Train the graph once per fold to see how far one test can be trusted, and on shares of the rows to see whether more data helps.
type: how-to
area: evaluation
audience: user
status: experimental
since: 1.0.8
owner: evaluation
last_reviewed: 2026-12-31
related:
  - test-a-trained-model.md
  - test-results.md
  - ../training/checkpoints-and-early-stopping.md
redirect_from: []
---

One test split is one draw: a lucky or unlucky split can make a model look
better or worse than it is. **Cross-validation** trains the open graph once
per fold and scores each fold once. A **learning curve** trains it on
growing shares of the rows and shows whether more data would help. Both are
views of Data Studio's **Results** job.

## Before you start

- The graph compiles and trains with **Train** (F5), or it trains nothing
  and its Data Split's rows come through a model step (a Cox Model,
  Gradient Boosting, a Random Forest, a Decision Tree or a blend of them;
  see [A graph that fits a model step](#a-graph-that-fits-a-model-step)).
- The Data Split's **Parts are made of** is **Rows**. With **Whole
  classes** the run is refused: the folds are drawn from the rows, so every
  class would be in every fold.
- Train is not running: a cross-validation or learning-curve run waits
  while Train runs, and Train waits while one of them runs.

## Cross-validate the graph

1. Choose **Train > Evaluate > Cross-validate** (or **Tools > Evaluation >
   Cross-Validation**). Data Studio opens **Results > Cross-validation**.
2. Set **Folds** (typed, 2 to 20), **Repeats** (1 to 10: each draws new
   folds with the next seed and trains every fold again), **Keep class
   shares** (stratified folds for classes; **Keep event shares** for a
   time-to-event graph, none for numbers), **Validation part** and
   **Seed**. A time-to-event graph also has **Strata column**.
3. Click **Run**.

Run goes through Train's own path: the graph is compiled and checked, data
that is not loaded is loaded, the memory question is asked when it applies,
and the graph's data steps run. Then, instead of one training, the graph is
trained once per fold, with fresh weights each time:

- the rows are the table less the graph's own **test rows** (the ones
  **Train > Test** tests on), so those stay unseen. A separate **Test**
  input on the Data Split also stays out of every fold;
- when the graph has data steps before its Data Split (Missing Value,
  scalers, encoders, a Cox Model, ...), each fold runs them again from the
  Data Input's rows, and the steps that learn from the data (a mean, a
  scale, a vocabulary, a model) learn from that fold's training rows only.
  The fold it scores never shapes them, so the scores are not flattered.
  These runs keep no files: the project's prepared data, models and
  exports stay as they are;
- each fold trains on all of its training rows and is scored on all of the
  rows it holds out. With the Data Loader's **Rows to use** set to a share or to
  one batch it trains on those only, and the results say the folds are a try;
- each fold trains with the graph's epochs (or its **Stop after**), batch size,
  optimizer and device. Without a **Validation part** it trains every epoch and is scored
  at the last: early stopping and the best-epoch restore would pick the
  epoch by the fold being scored. With one, the fold keeps part of its
  training rows (with the same class or event shares) to pick the best
  epoch and stop early as the graph does, and is scored with that epoch's
  weights. The part's share is the Data Split's validation share of its
  training and validation rows (70 / 15 / 15 gives 15 / 85, 18% of each
  fold's training rows); the setting and the results show it. The
  validation part is on by default for a time-to-event graph only;
- each fold is scored by the test code: accuracy, macro F1 and loss
  (numbers: MAE, RMSE, R²; time to event: the C-index).

### A time-to-event graph

A graph with a Cox Loss is scored by each fold's C-index on the rows it
holds out. The folds and the validation part keep the table's share of
events (the validation part keeps it even with **Keep event shares**
off, since its C-index picks the best epoch), the best epoch is the one
with the best validation C-index, and with **By strata** on (a **Strata
column**, the Cox Loss's by default; a column the table does not have is
refused before anything trains; the picker lists the Data Input's columns
once its rows are loaded, or the columns of the table the graph's data steps
give once they have run, until a step or the Data Split is changed or a later
run of the steps fails)
each C-index is scored inside each group of that column and averaged, with
each group's C-index in its own column. A setting that would leave a fold
with fewer than 2 events is refused before anything trains (*Too few events
for 5 folds: the smallest fold would hold 1 event*), and so is one that
would leave a fold's validation part with fewer than 2 events. There are no accuracy,
F1 or loss columns. The learning curve does not report a C-index yet and
refuses a time-to-event graph.

### A graph that fits a model step

A graph with no loss whose Data Split's training rows come through a model
step (for example *rows -> Cox Model -> Data Split*, the
`time_to_event_cox_model` example) is cross-validated without training.
Run skips the compile check (there is no network to compile). Data that is
not loaded is loaded first: the Data Inputs that feed the training rows (a
Test input on the Data Split is read by no fold, so it is not loaded). When
one cannot be loaded, nothing runs and the view says which and why, for
example *Could not finish: Not started: could not load Rows (the file was
not found).* Then,
for each fold, the graph's data steps run
again with that fold's marks: the model is fitted on the fold's
training rows only, and the fold is scored by the model's answer for the
rows the fold holds out. Each fold has the same data checks as a
pipeline run, keeps no files (not the model file either) and
leaves the project's prepared data as it is.

| Model step | A fold's scores |
| --- | --- |
| **Cox Model**, **Gradient Boosting** with **Objective** time to event | C-index of the risk |
| **Gradient Boosting** with **Objective** numbers | MAE, RMSE, R² |
| **Gradient Boosting** with **Objective** classes, **Random Forest**, **Decision Tree** | accuracy, macro F1 |
| **Combine Predictions** of such steps | the scores of what they predict, for the combined column |

**One answer is scored**: the prediction column that no later step uses. A
model step uses an earlier answer when its **Feature columns** name it, a
**Combine Predictions** node when its **Prediction columns** do. With *Cox
Model -> Random Forest* where the forest's features name the risk, the
forest's classes are scored. Two model steps that do not use each other give
two answers, and Run refuses the graph and names both: keep one, or blend
them. The steps that learn from every row (KNN, the SVMs, K-Means and the
others in
[Steps learn from the Train rows](../../concepts/steps-learn-from-train-rows.md))
cannot give the answer: they have seen the rows a fold holds out. For the
same reason a model step that reads what one of them gave (a KNN's class, a
cluster id, a UMAP's columns, a regression's residual) is refused, also when
it reads it through another model step or a blend, and so is a blend that
ranks inside a cluster id. A model step with no **Feature columns** takes a
cluster id or a UMAP's columns, as it takes any number column. When a data
step stands between such a step and the model, Run refuses the graph too,
because that step may have given the column another name: move the KNN or
K-Means after the model step. (A Row Count Check changes no table, so it is no
reason.)

An answer is followed by its column's name. A blend has to name the column
the model step wrote: a copy of it under another name (a **Rename Columns** or
a SQL step in between) is a data column to the blend.

**A blend** is scored by its combined column; each fold fits every model
step behind it. The steps must learn the same thing: risks of the same time
and event columns, or numbers of the same target with **Combine by** set to
**mean** (a rank average of numbers is not on the target's scale). A model
step's risk cannot be listed in **Lower means sooner**: a higher risk means
the event sooner already. Class labels cannot be combined. A blend may also
name a column of the data beside the model steps' answers. The rank average
ranks every row of a group in the fold's table, whatever part the row is in,
as in a pipeline run. The example graph
`examples/cyxgraph/time_to_event/time_to_event_blend.cyxgraph` blends a Cox
Model and boosted trees; its README compares the blend with each of them.

- There are no epochs, so there is no **Validation part** (the setting is
  not shown) and the results have no best-epoch or epoch columns.
- A model step gives a class, not probabilities, so classes have no loss: no
  *val loss* in the results, the table or the CSV. A fold stands out by a
  low accuracy instead.
- **Keep event shares** keeps the table's share of events in each fold, by
  the model's **Event column**. When a data step makes that column (a
  **Rename Columns** before the Cox Model), the folds keep the shares of the
  Data Input's own **Event column**; when the Data Input names none, the
  folds are not stratified. The settings line from a Cross-Validation node
  says which (*event shares kept by the Data Input's 'status' (the data
  steps make 'event')*, or *event shares not kept*); before the rows are
  loaded it says *event shares kept if the rows hold an event column*.
- **Keep class shares** does the same for classes, by the model's **Target
  column**, else by the Data Input's own **Label column**. Numbers have no
  shares to keep.
- **Strata column** (time to event) is the setting's alone (there is no Cox
  Loss to take one from): **None** gives one C-index per fold. A strata
  column asked for with classes or numbers (in a Cross-Validation node) is
  refused.
- A fold too small for its events is refused as above (*Too few events for
  5 folds...*). The learning curve refuses a graph that fits a model step.
- Every row a fold holds out is scored. A row with no label, number, time or
  event, or with no answer (a feature with no value), stops the run, which
  says how many: fill or drop such rows before the model step.
- A column with one value in a fold's training rows is left out of that
  fold's Cox Model fit (coefficient 0). The results' note says which fold and
  which column (*Fold 2: left out of the fit, one value in every row: 'flag'
  (coefficient 0).*), for a blend with the name of the step.

A graph that trains a network after a model step (*Cox Model -> Data
Split -> Dense ... Cox Loss*) is not such a graph: its loss says what is
scored, as above. Each fold refits its model steps on the fold's training
rows, then trains.

A Data Split with a separate **Validation** input cannot be
cross-validated (each fold carves its rows from the training rows): Run
says so; remove that input first. When the data steps read more than one
Data Input, join the tables into one input first.

It runs in the background (**Background Tasks** shows *Cross-validation:
repeat 2 of 3, fold 3 of 5*; a time-to-event run's progress line also shows
the running fold's validation C-index), with the folds listed as they
finish; **Cancel** stops it. The time left comes from the folds already
finished; during the first fold it is *up to* a time when a validation
part may stop folds early. A run that fails says why under the settings
and Run is ready again. A finished run shows in Data Studio's Results
stage (*cross-validation: 5 folds × 3 repeats*) and as the footer's last
run. Its results stay with the graph and project it ran on: loading
another graph, clearing it or opening another project clears them.
It does not touch the trained model in use, its checkpoints or the Training
Dashboard.

### Read the answer

- The mean with its spread (*Accuracy 91.9% ± 3.7 over 5 folds*; *C-index
  0.725 ± 0.023 over 5 folds × 3 repeats*) and the range; with a validation
  part, the best epoch's median and range; for time to event each strata
  group's mean and the events per fold.
- A sentence on what to expect on new rows, with the latest test beside
  it: inside the folds' range, or a lucky or unlucky split.
- Bars per training with the mean, and the fold table. With repeats,
  **Show** picks every repeat or one; the table and its mean row follow
  it. In a narrow panel the table scrolls sideways with Repeat and Fold
  kept in view.
- A fold that stands out (*Fold 5's loss is high (2.663) though its
  accuracy is not low: a few mistakes made with great confidence*; for
  time to event a C-index below the mean less 1.5 standard deviations),
  and a strata group that scores lower than another in most folds.

**Export CSV...** saves one row per training.

The runner matches PyTorch training the same graph on the same folds:
every fold's accuracy and loss fall inside the spread of 8 seeds. For a
time-to-event graph (scored by lifelines), every fold's held-out C-index,
plain and inside the strata, falls inside the spread of 8 seeds; and from
the same starting weights as one PyTorch run, the validation C-index after
every epoch, the best epoch, the best validation C-index and the held-out
C-index match that run. For a graph that fits model steps, each fold's
scores agree with other packages fitted on the same folds: lifelines for the
Cox Model, xgboost for boosted trees with a time to event, scikit-learn for
boosted numbers and the Decision Tree, and pandas' ranks for a blend.

## Train on all rows

The folds measure the graph; they do not leave a model to use. After a
finished run of the open graph, **Train on all rows...** (last in the
row of buttons) trains the graph once more on every row the folds used.
That means the graph's training and validation rows together, with fresh
weights and no validation part. The graph's test rows stay out, so
**Test** can still score the model.

1. Click **Train on all rows...**. A card opens under the buttons.
2. Check **Epochs**. With a validation part it starts at the median best
   epoch of the folds' trainings (*median best epoch of the 15 runs
   (29 .. 100); the graph says 100*). Without one it starts at the graph's
   epochs. Type another number, or use - and +.
3. Click **Train**. While the run starts the card shows *Starting the
   training...* with **Cancel**. Once it has started the card says so
   (*Training on all rows started: 1,275 rows, 74 epochs. Watch it in the
   Training Dashboard; Test scores it on the 225 test rows when it ends.*).
   When it does not start, the card says why (*Not started: ...*).

The run is an ordinary Train: the Training Dashboard shows it, it writes
checkpoints, and the model it makes replaces the trained model in use.
Batch size, optimizer and device are the graph's. Early stopping is off,
and no best epoch is restored (there is no validation part to choose one).
When the graph has data steps before its Data Split (a Standard Scaler, a
Missing Value fill), they run again first. This time they learn from every
row the folds used and never from a test row. Rows are marked on the Data
Input's rows before the steps run, as the folds marked them (a normal
**Train** marks the steps' output), so the test rows are exactly the rows
the folds left out. The table the run trains from is listed as
`train_on_all_rows_1` (a new number for each run). The table of the
trained model in use stays until a new run's model replaces it.

The button is disabled, with the reason on hover, while Train or another
run is going and after the graph changed since the run (*The graph changed
since this run: run again first*). Any added or changed node counts as a
change, except the node **Add to the graph** adds after the run: it hands
the rows on as they are, so the run still stands.
A time-series graph also has the button disabled: its own split cuts it
in time order, so train it with **Train**. With a separate Test input on
the Data Split, the card names it (*test rows from the Test input (299)
kept out*). Every row of the table trains, and Test scores that input.

**A graph that fits a model step** trains nothing, so the button reads **Fit
on all rows...**. **Fit** runs the graph's data steps once with every row the
folds used as the training rows. The model (for a blend, every model step) is
fitted on them, and the graph's test rows (its own share, or a separate Test
input) are scored by its answer as a fold's rows are: the C-index, accuracy
and macro F1, or MAE, RMSE and R². A separate Test input that is not
loaded yet is loaded for the fit. No fold reads that input, so loading or
changing it is no change to the graph: the run still stands. When the run
had a strata column
the C-index is scored inside its groups. While it fits, the card shows
*Fitting on all rows...* with **Cancel**. Then it shows the result
(*Fitted on all rows: 1,201 rows (736 events). C-index on the 299 test rows
(183 events): 0.720.*; for classes *Accuracy on the 299 test rows: 91.6%,
macro F1 0.914.*). Nothing is kept: the trained model in use, the
project's prepared data and the model steps' files stay as they are.
Checked against lifelines on the same rows: the Cox Model's coefficients and
the test rows' C-index agree to 1e-6.

## Draw a learning curve

1. Choose **Train > Evaluate > Learning Curve** (or **Tools > Evaluation >
   Learning Curves**). Data Studio opens **Results > Learning curve**.
2. Set **Training rows**, the shares of each fold's training rows (typed:
   *10%, 25%, 50%, 75%, 100%*), **Folds** and **Seed**.
3. Pick the **Score**: accuracy, macro F1 or loss (numbers: MAE, RMSE, R²).
4. Click **Run**.

The graph is trained on each share and scored both on the rows it trained
on and on the fold. As in cross-validation, the data steps before the Data
Split learn from the fold's training rows only, never from the fold. The plot shows training against validation with
one-standard-deviation bands; the table has the gap at each size. The
sentences say where validation levels off (or that it still improves, so
more rows would help) and what the gap at full size means: memorising, or
a model that needs more information rather than more rows.

Loss and accuracy per epoch of one run stay in the
[Training Dashboard](../../main-window/training-dashboard.md).

## Keep the settings in the graph

The **Cross-Validation** and **Learning Curves** nodes (Analytics) keep the
settings in the graph, on the data path the way Data Split is. **Add to the
graph** in the view puts one after the Data Input the training rows come
from (a Test input on the Data Split is not it; when the training rows read
several Data Inputs, add the node from the palette). Data passes through them
unchanged, so Train trains as usual. When the graph has one, **Run** (and
**Train > Evaluate**) uses its settings, and the view says so. The example
graph `examples/cyxgraph/time_to_event/time_to_event_cross_validation.cyxgraph`
keeps its settings this way; its README gives the figures of a run.

| Node | Settings (defaults) |
| --- | --- |
| Cross-Validation | `folds` (5; 2 to 20), `repeats` (1; 1 to 10), `stratified` (true), `validation_part` (`auto`: on for time to event only; `on`, `off`), `by_strata` (true; off: no strata), `strata_column` (a column of the data; empty: the Cox Loss's), `seed` (42), `results_table` (`cross_validation_results`) |
| Learning Curves | `folds` (5), `seed` (42), `train_sizes` (`10%, 25%, 50%, 75%, 100%`), `results_table` (`learning_curve_results`) |

A finished run is published as a table named by `results_table`: one row
per training (`repeat`, `fold`, `share`, `train_rows`, `val_rows`; with a
validation part `fit_val_rows`, `best_epoch` and (classes and numbers) `best_val_loss`; the validation scores,
for time to event `val_events`, `val_c_index`, one `val_c_index_<group>`
per strata group and `best_val_c_index`; a learning curve's training
scores; `epochs`, `seconds`). A graph that fits a model step has no
`epochs` column, and for classes no `val_loss`. It is the
node's second output (**Results**), so a Plot or Data Output node can use
it, and Data Studio lists it like any table.

## Related

- [Test a trained model](test-a-trained-model.md)
- [Read test results](test-results.md)
- [Plot data](plotting.md)
