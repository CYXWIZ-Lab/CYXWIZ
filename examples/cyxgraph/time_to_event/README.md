# Time to event (Cox Loss and the C-index)

**Graphs:** `time_to_event.cyxgraph` (a network and the Cox Loss),
`time_to_event_cross_validation.cyxgraph` (the same network with its
cross-validation settings kept in the graph),
`time_to_event_cox_model.cyxgraph` (the classic Cox model),
`time_to_event_blend.cyxgraph` (the Cox model and boosted trees, blended) and
`time_to_event_two_tables.cyxgraph` (a Cox model on two tables, to score new
rows without the Engine).
**Guides:**
[Train a time-to-event model](../../../docs/user-guide/training/time-to-event.md),
[Fit a classic Cox model](../../../docs/user-guide/training/classic-cox-model.md),
[Cross-validate a graph](../../../docs/user-guide/evaluation/cross-validation-and-learning-curves.md),
[Compare time to event in Explore](../../../docs/user-guide/data-studio/time-to-event.md),
[Run a table model without the Engine](../../../docs/user-guide/deployment/run-a-table-model-without-the-engine.md).

A network gives each row one number, its log risk (higher: the event is
expected sooner), trained with the **Cox Loss** on a time column and an event
column. Time to event is also called survival analysis.

```
Rows (label duration, event event) -> Data Split -> Data Loader -> Dense 16 -> ReLU -> Log risk (Dense 1)
                                                         | labels                          |
                                                         +--------------> Cox Loss <-------+ -> Adam
```

## The data

Made up, no download needed. `make_data.py` writes `time_to_event.csv` and
prints the figures below (it needs numpy; with lifelines installed it also
prints the reference C-indexes). It also writes the two tables of
[the graph that is exported](#score-new-rows-without-the-engine), and files of
new rows for them:

```bash
python examples/cyxgraph/time_to_event/make_data.py
```

- 1,500 rows: `id` (text), `x1`, `x2`, `x3` (the measures, standard normal),
  `duration` (the time, above 0), `event` (1 the event happened, 0
  censored), `group` and `variant` (`A` or `B`, at random, text).
- Each row's true log risk is `0.8 x1 - 0.5 x2` (`x3` is noise). The time to
  the event is exponential with rate `0.01 exp(log risk)`; each row is
  followed for a uniform 20 to 220 time units and censored at that time when
  its event comes later.
- 919 events, 581 censored (39%), time 0.1 to 219.7.
- References on every row (lifelines 0.30.3): the C-index of the true log
  risk is 0.732; lifelines' `CoxPHFitter` reaches 0.732 with coefficients
  x1 0.850, x2 -0.520, x3 0.038.

The text columns (`id`, `group`, `variant`) are not features: the model
reads `x1`, `x2` and `x3`.

## Run it

1. Open the graph (**File > Open**). Open the **Rows** node's settings:
   **Label column** is `duration` and **Event column** is `event`, with the
   summary *919 events · 581 censored (39%) · time 0.1 to 219.7*.
2. Click **Train**. The Data Split keeps 70% of the rows for training (one
   batch of 1,050: every risk set holds every training row), 15% for
   validation and 15% for the test; 100 epochs, Adam 0.005, seeds 7.
3. Watch the Training Dashboard: **Validation C-index (mean of 2 strata)**
   with its best epoch, **Validation loss**, **Train C-index** and
   **Batches with no event** (0 of 1). The best checkpoint is the epoch with
   the highest validation C-index.
4. Click **Run Test**: the headline reads **Test C-index**, then each
   variant's value, for example *0.72 (A 0.73, B 0.71)*.

Expected result: a validation and test C-index near the true log risk's
0.73 (the split and the network's weights move it by a few hundredths);
one batch per epoch, none without an event.

Things to try:

- Clear the Cox Loss's **Strata column**: the C-index is of every row
  together.
- Set the Data Loader's **Batch size** to 32: each row is compared only with
  the rows of its batch, and the C-index learns more slowly.
- Clear the Data Input's **Event column**: Compile refuses the graph and
  names the field.

## The classic Cox model

`time_to_event_cox_model.cyxgraph` fits the Cox proportional hazards model on
the same rows, with no training loop:

```
Rows -> Cox Model (time duration, event event, features x1, x2, x3) -> Data Split
```

As any data step before a Data Split, the **Cox Model** learns from the
Split's Train rows (70%, seed 7).

1. Open the graph and click **Execute Pipeline** (Studio bar, Data Pipeline
   mode).
2. The Cox Model's outcome line reads *Train C-index 0.732 (1,050 rows) ·
   validation 0.735 (225 rows) · test 0.727 (225 rows) · 5 iterations*.
3. Open its **Coefficients** output: x1 0.822 (p about 1e-71), x2 -0.536
   (p about 1e-37), x3 0.057 (p 0.17): x1 raises the risk, x2 lowers it, x3
   is noise, as the data was made. **Predictions** holds each row's `risk`.

Fitted on every row (delete the Data Split), it gives lifelines'
`CoxPHFitter` figures above: coefficients 0.850, -0.520 and 0.038, C-index
0.732.

To score new rows on a computer without CyxWiz, write the graph as a folder
that Python runs:

```bash
cyxwiz-engine --export-package examples/cyxgraph/time_to_event/time_to_event_cox_model.cyxgraph cox_package
```

[Score new rows without the Engine](#score-new-rows-without-the-engine) below
goes through all of it, on a graph with two tables.

## Cross-validate it

One split gives one C-index, and another seed moves it by a few hundredths.
Cross-validation trains the graph once per fold and reports the mean and the
spread, so two models can be told apart.

`time_to_event_cross_validation.cyxgraph` is the network graph with a
**Cross-Validation** node after the rows:

```
Rows -> Cross-Validation (5 folds, seed 42) -> Data Split -> Data Loader -> Dense 16 -> ReLU -> Log risk -> Cox Loss -> Adam
```

Data passes through the node unchanged, so **Train** trains as before. The
node keeps the settings in the graph: 5 folds that keep the share of events,
a validation part that picks each fold's best epoch (`validation_part`
`auto`), and the C-index scored inside each `variant` (the Cox Loss's strata
column).

1. Open the graph and choose **Train > Evaluate > Cross-validate** (or
   **Run** in **Data Studio > Results > Cross-validation**). The settings
   line reads *From the graph's node "Cross-Validation": 5 folds, event
   shares kept, validation part 18% of the training rows, strata variant,
   seed 42*.
2. The folds use the 1,275 rows the Data Split does not keep for its test
   (777 events); the graph's 225 test rows stay out. Each fold trains on
   about 840 rows, picks its best epoch on 180 validation rows and is scored
   on the 255 rows it held out (155 or 156 events).
3. The answer, about two minutes later on an integrated graphics card:
   **C-index 0.723 ± 0.012 over 5 folds**, with *variant A 0.743 · B 0.703*,
   *range 0.709 .. 0.737* and *best epoch 51 (42 .. 74)*. The results are
   also a table, `cross_validation_results`, one row per fold.
4. Click **Train on all rows...**, then **Train**: the graph trains once
   more on all 1,275 rows for 51 epochs (the folds' median best epoch), with
   no validation part. The Training Dashboard shows the run, and its last
   lines read *Held-out test: C-index 0.719 (A 0.735, B 0.702)* on the 225
   test rows no fold saw.

The classic Cox model needs no node for this: open
`time_to_event_cox_model.cyxgraph` and choose **Train > Evaluate >
Cross-validate**. Nothing trains; the Cox Model is fitted once per fold, in
under a second: **C-index 0.733 ± 0.012 over 5 folds** (*range 0.713 ..
0.745*). **Fit on all rows...**, then **Fit**, answers *Fitted on all rows:
1,275 rows (777 events). C-index on the 225 test rows (142 events): 0.727.*

On these rows the two models are within one spread of each other, and both
are near the true log risk's 0.732: the data was made with a linear risk, so
the network has nothing more to find. The network's figures are from the
OpenCL device of an Intel UHD 630 and can move a little on another device;
the Cox model is fitted on the processor, so its figures do not depend on
the device.

## Boosted trees, and a blend

`time_to_event_blend.cyxgraph` fits two models of different kinds on the same
rows and combines their risks:

```
Rows -> Cox Model (risk) -> Boosted Trees (risk_trees) -> Blend (combined) -> Data Split
```

- **Boosted Trees** is a **Gradient Boosting** node with **Objective** time to
  event: 50 rounds, learning rate 0.1, trees of depth 2. It reads the same
  three measures, not the Cox Model's risk.
- **Blend** is a **Combine Predictions** node: each risk becomes its rank among
  the rows, and `combined` is the average of the two ranks. The two risks are
  on different scales, and ranks do not mind.

1. Open the graph and click **Execute Pipeline**. The Cox Model's outcome line
   is the one above; the Boosted Trees' reads *Train C-index 0.752 (1,050
   rows) · validation 0.733 (225 rows) · test 0.719 (225 rows) · 50 rounds*.
   The trees fit the Train rows better than the Cox Model (0.732) and new rows
   no better: that gap is what cross-validation measures.
2. Choose **Train > Evaluate > Cross-validate**. Each fold fits both models on
   its own training rows and is scored by the blend's `combined`:
   **C-index 0.730 ± 0.012 over 5 folds** (*range 0.713 .. 0.744*).
   **Fit on all rows...**, then **Fit**, answers *C-index of 'Blend' on the 225
   test rows (142 events): 0.723.*

The same five folds for each model alone, and for the blend:

| Graph | C-index over 5 folds |
| --- | --- |
| Cox Model alone | 0.733 ± 0.012 |
| Boosted Trees alone | 0.723 ± 0.012 |
| The blend | 0.730 ± 0.012 |

The blend does not win here, and it should not: the data was made with a
linear risk, which is what a Cox model assumes, so the trees have nothing to add.
Cross-validate a blend against its best single model before you keep it. A
blend helps when the models are about equally good and err on different rows.

The blend is exported as the Cox Model graph is:

```bash
cyxwiz-engine --export-package examples/cyxgraph/time_to_event/time_to_event_blend.cyxgraph blend_package
```

`combined` is a rank among the rows scored together, and the package's program
says so: score all rows you want to compare in one file.

## Score new rows without the Engine

`time_to_event_two_tables.cyxgraph` learns from two tables: one row per unit,
and several readings of each unit.

```
Units -----------------------> Join -> Missing Value -> Cox Model (risk) -> Data Split
Readings -> Readings per unit -^
```

- `units.csv` holds 400 units: `unit_id`, `x1`, `x2`, `duration` and `event`.
- `readings.csv` holds 3 to 6 readings of each unit: `unit_id`, `day` and
  `reading`. Every 20th unit has none.
- **Readings per unit** (**GroupBy**) gives each unit the mean of its readings
  and their number, and **Join** (an **SQL Query**) puts both beside the unit.
  **Missing Value** fills in the mean of a unit without a reading: with the
  mean of the Train rows, for new units too.

1. Write the graph as a folder, the *package*, from the folder that holds
   `examples`. No window opens:

   ```bash
   cyxwiz-engine --export-package examples/cyxgraph/time_to_event/time_to_event_two_tables.cyxgraph units_package
   ```

   On Windows, add `2>&1 | Out-Host` in PowerShell, so that the terminal waits
   and shows what the Engine prints. The folder then holds:

   | File | What it is |
   | --- | --- |
   | `README.md` | How to run this package, and the columns each file of new rows needs |
   | `plan.json` | The steps, with the query each one runs |
   | `model/n6_cox.json` | The fitted Cox Model |
   | `predict.py`, `prepare.py` | The programs |
   | `requirements.txt` | The three Python packages they need, with their versions |
   | `LICENSE` | The programs' licence, Apache 2.0 |

2. Copy the folder to any computer with Python 3.10 to 3.13; CyxWiz is not
   needed there. Here it stays where it is:

   ```bash
   python -m pip install -r units_package/requirements.txt
   ```

3. Score the new units. `new_units.csv` holds 40 units that are not in
   `units.csv`, without `duration` and `event`; `new_readings.csv` holds three
   readings of each, and again none for every 20th. Each file goes to a Data
   Input by its name:

   ```bash
   python units_package/predict.py --input "Units=examples/cyxgraph/time_to_event/new_units.csv" --input "Readings=examples/cyxgraph/time_to_event/new_readings.csv" --output risks.csv --columns unit_id,risk
   ```

   It prints:

   ```text
   Worked out over several rows at a time, the new rows alone: 'Readings per unit'. Score all rows that belong together in one file.
   40 rows of 'Units', 114 rows of 'Readings' read, 40 scored, 0 without a prediction
   ```

`risks.csv` holds the risk of each new unit; a higher risk means the event is
expected sooner. The numbers are the Engine's own, to 1e-6. The first line is
about the readings: give all readings of a unit in one file, or its mean is
another one.

[Run a table model without the Engine](../../../docs/user-guide/deployment/run-a-table-model-without-the-engine.md)
has the options of the command, and what to do when it refuses a graph. It
refuses the network graph of this folder, for example, and says that a trained
network is exported with **File > Export Model**.

## Look at the rows first

In Data Studio, pick the rows and open **Explore > Time to event**: **Time
column** `duration` and **Event column** `event` come from the Data Input.
Compare groups by `group`: `group` was drawn at random, so the curves overlap
and the log-rank test finds no clear difference (chi-square 0.57 on 1 df,
p 0.45). Compare by `x1`: the number column is cut into four groups of about
375 rows, the curves part widely and p is below 0.0001.

## Export the test predictions

After **Run Test** on the network graph, **Results > Test > Export
predictions** starts on the `id` column and writes `id,prediction` with each
test row's risk.
