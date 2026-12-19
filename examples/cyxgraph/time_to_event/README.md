# Time to event (Cox Loss and the C-index)

**Graphs:** `time_to_event.cyxgraph` (a network and the Cox Loss) and
`time_to_event_cox_model.cyxgraph` (the classic Cox model). **Guides:**
[Train a time-to-event model](../../../docs/user-guide/training/time-to-event.md),
[Fit a classic Cox model](../../../docs/user-guide/training/classic-cox-model.md),
[Compare time to event in Explore](../../../docs/user-guide/data-studio/time-to-event.md).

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
prints the reference C-indexes):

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
