---
title: Training Dashboard
description: "The panel that follows a training run: its state, the cards and charts, how it ended, the active model and the runs of the session."
type: reference
area: training
audience: user
status: stable
since: 1.0.7
owner: training
last_reviewed: 2026-12-31
related:
  - ../user-guide/training/train-and-watch.md
  - ../user-guide/training/checkpoints-and-early-stopping.md
  - ../user-guide/training/studio-debugger.md
  - toolbar.md
redirect_from:
  - ../usage/training_dashboard.md
---

The **Training Dashboard** follows a model's training run: where it is, how
the curves go, how it ended and which model the Engine holds after it. Open
it with **Train > Training Dashboard** or the **Training** button in the
sidebar; it also opens by itself when you press **Train**. By default it
sits at the bottom right, beside the Studio Debugger, and it can have a
window of its own (right-click its tab: **Move to its own window**; see
[Windows of their own](layouts-and-docking.md#windows-of-their-own)).
For the steps of a training run, see
[Train a model and watch it](../user-guide/training/train-and-watch.md).

## The header

The first card says what the run is doing, in plain words.

- **State**: *Training*, *Paused*, *Waiting for the GPU* (another run holds
  it; this one starts when that one ends), *Preparing*, *Completed*,
  *Early stopped*, *Stopped*, *Failed*, *Preparation failed*, *Model loaded*
  (a checkpoint loaded for testing) or *Idle*. Next to it: "Epoch 6 of 10 ·
  batch 10 of 12" while it trains, "All 10 epochs in 2.2s" when it is done,
  or "7 of 10 epochs in 1.5s, stopped during epoch 8". A run continued with
  **Train > Resume a run...** timed only the part after its checkpoint, and
  says which epochs that covers: "All 10 epochs (resumed after epoch 6;
  epochs 7-10 in 1.4s)".
- **Pause** / **Resume** and **Stop** while a run trains; no **Pause**
  while it waits for the GPU (it has not started; a run paused before its
  wait keeps **Resume**). Stop ends the run at the next batch and keeps the
  model as it is. **More** holds **Stop and keep a checkpoint** while a run
  trains (a resume checkpoint at the batch it is on, then the stop; greyed
  when the Data Loader keeps no resume checkpoints), **Export metrics
  (CSV)...**, **Export runs (CSV)...** and **Clear all...** (see
  [Exports and clearing](#exports-and-clearing)).
- The bar shows the share of all epochs done (hover for the percentage).
- **Where it runs**: "Runs on the CPU (ArrayFire CPU) · compatibility policy",
  or a GPU with its name ("CUDA (GeForce GTX 1050 Ti) · strict policy"). When
  the chosen GPU failed its check and the run moved to the CPU, the line says
  so. A resumed run adds "resumed after epoch 6, exact" (or "not exact";
  hover for why, also under **Run details > Resumed**). Hover it for the
  backend and device codes. Once the run has ended, the
  **Expected path** row under **Run details > Where it ran** says whether each part of the run took
  the path expected on the device, and why when one did not (or, when the
  run moved off the device you chose, why it moved and what to do): see
  [The expected compute path and Strict + path](../concepts/expected-compute-path.md).
- **The data**: the dataset, its training, validation and test rows and the
  batch size ("digits_8x8 · 1,433 training, 176 validation, 188 test rows ·
  batches of 128").
- Warnings from the run (a data transfer, a device fallback, memory) show
  under these lines.
- **While it trains**: "Latest batches: loss 0.5287 · accuracy 90.70%
  (204 batches/s)", the mean of the batches since the last chart point.
- **When it ends**:
  - how it ended: "Finished: every epoch ran.", "Stopped early: the
    validation loss did not improve for 3 epochs.", "Stopped: you stopped
    the run before its last epoch." or "Failed:" with the reason; a run
    continued with **Train > Resume a run...** that this graph cannot
    continue says "Not resumed:" with the reason ("Not resumed: the batch
    size is 32; the checkpoint's run trained with 64.");
  - a run refused for missing values (empty cells or NaN it met while it
    read the data) says so, and the card under it offers the same fix as the
    Cannot-start-training report (Fill these columns, Drop these rows, Drop
    rows without a label, Undo, Show on canvas), then **Train again**; its
    stop code is `missing_values` (see
    [Fix missing values before training](../user-guide/graph-editor/fix-missing-values.md));
  - the active model, the one the Engine keeps for testing and export: "the
    best validation checkpoint, epoch 10 (validation loss 0.2554, accuracy
    92.61%)", or "the final state of the run" when no checkpoint was kept.
    A run whose best epoch is chosen by a measure of its own names that
    measure first: a time-to-event run "(validation C-index 0.721, loss
    4.3125)". So does a checkpoint of such a run that you load for testing.
    The best is put back whole: its weights with the optimizer and the
    learning rate schedule as they were at that epoch, so training on from it
    continues from the best epoch, not from the last one. A run continued
    from a resume checkpoint ends on the best of the whole run, the epochs
    before the stop included;
  - the held-out test, when the split has test rows: "Held-out test:
    accuracy 94.15%, loss 0.2220 (188 rows the model never saw)". A
    regression run shows the loss and the mean absolute error. A run with
    the **Preference Loss (DPO)** adds the test pairs' margin and reward
    accuracy ("..., margin 1.2500, reward accuracy 75.00%").

### If the training device needs verification

If **Preparation failed** says the selected device needs verification,
open **Preferences > Devices**. Find the device you want to train on and
choose **Verify** or **Verify again**. Wait for **Verified**. If you also
want CPU recovery under the compatibility policy, verify the CPU separately.

When the device was the only blocker, the dashboard clears the failure
once the selected device is ready. Press **Train** to try again. Verification
never starts a run on its own. If the message also lists a graph or data
problem, correct it and use **Compile** to check again.

## Run details

**Run details**, under the header, holds the codes and figures behind those
lines. It is folded at first; the line beside it says what it holds. When the
dashboard is wide its groups sit side by side, otherwise one under the other.

- **The run**: the stop code (`completed_all_epochs`,
  `validation_loss_plateau_patience_3`, `stop_after_steps_5000`, ...), the
  share of the training time the model waited for its batches with what to
  change when it is large (see [Waiting for data](#waiting-for-data)), the rows
  a try was trained on, the checkpoint's epoch and step
  and its path, the batches (samples in each, how often the optimizer
  updates, how often the charts get a point), the last batch's loss while it
  trains, and the engine tasks running beside the run.
- **Where it ran**: everything the run recorded about its device: residency,
  the requested and effective backends and their qualification, the device's
  identity, the execution check and policy, placement, transfers and
  synchronizations with their reasons, the placement of each stage, and the
  latest pin-memory transfer.
- **Data**: for a graph with preparation steps, the prepared data's status,
  file, manifest, cache key and folder, the memory estimate and what the
  process used, and the cache limit. The Data preparation card below the
  charts keeps the steps, the cache size and the cache actions.

Long paths and keys wrap inside the dashboard instead of running past its
edge.

### Waiting for data

**Waited for data** is how much of the last epoch's training pass the model
stood still because its next batch was not ready. A batch that was already
waiting in the queue costs nothing. From 10% on, the line says what helps, in
this order:

1. **Prefetch** (the Data Loader's **Batches** tab), when it is 0: the next
   batches are made while the model trains. Rows with an answer for each token
   are not made ahead, so it is not proposed for them.
2. **Worker threads** (**Advanced**), for a table whose columns are converted for
   every batch, while there are fewer threads than columns and than this computer
   allows. It is not proposed for images and audio: their files are read once,
   before the first batch, and one thread makes the batches. A table held on the
   device has nothing to convert either.
3. Otherwise the data steps themselves are slower than the model.

### A run on part of the rows

A run whose Data Loader has **Rows to use** set to a share of the rows or to
one batch is a try. Its scores say if the graph works, not how good the model
is, so they are marked wherever they are shown: in the header and Run details,
in **Runs** ("a try", below the whole runs), in the `note` column of
**Runs (CSV)**, in the run's saved record, in a cross-validation's summary and in
the `training_note` of an exported `.cyxmodel`.

## The cards

The cards show the last finished epoch: training loss and accuracy, then
validation loss and accuracy, each with its change since the epoch before and
its best epoch. While the next epoch runs, the training cards add the latest
batches as a second figure. The validation loss card says how far it is from
the training loss at the same epoch. The last card is the time left while the
run trains (with the samples per second, timed over the training pass without
its validation) and the total time once it is done. A run judged by its own
measure, such as a C-index or an SI-SDR gain, has that measure's cards in place of
the accuracy cards, and its curve. For a [Matching Pairs
Loss](../user-guide/training/losses-and-optimizers.md#matching-pairs) that is
**Validation mean recall**; hover it for the rows it is over and [what luck
gives](../user-guide/training/recall-of-matching-pairs.md). The training rows have
no recall. Beside it stand the **Scale** (and **Bias**) that the model learns, and
under the cards a table of the recalls of the Validation rows, at the best epoch or
the last one. The chip **Scale** in **Charts** opens a chart of the scale, and
**Metrics (CSV)** has a column for each of the two.

A token-window run adds a **Sequence Metrics** card with training and
validation **Token Accuracy**. Token tagging also shows **Entity F1**.

For **Preference Loss (DPO)**, use **Preference training** to inspect the
model graph and frozen reference. Switch between **Train**, **Validation**
and **Held-out test** to compare pair loss, margin, positive gains and
chosen-answer token accuracy. **No data** means the run has no measurement
for that split yet. The dashboard selects the test split when its results
arrive.

| Row | What it measures |
| --- | --- |
| **Margin** | The change in the chosen minus rejected log probability gap from the frozen reference, averaged over pairs. Each answer sums its supervised tokens. |
| **Reward accuracy** | The share of pairs with a positive margin. The preference panel calls this **Positive gains**. Ties do not count. |

The same figures are on the **Metrics** chart, one point an epoch
(**Train Margin**, **Val Margin**, **Train Reward Accuracy**, **Val Reward
Accuracy**), and they are kept in the run's resume checkpoints, so a run
continued with **Train > Resume a run...** draws them again. If you continue
an older checkpoint that predates these metrics, the chart starts each
series at the first training or validation epoch that recorded it.

## The charts

**Loss** and **Accuracy** (and **Metrics** for a run that reports others)
show every recorded point: inside each epoch and at its end. The epoch axis
covers the planned epochs from the start of the run. A run continued with
**Train > Resume a run...** first draws the epochs it had finished before it
stopped (each epoch's training and validation figures from its checkpoint),
then goes on from the epoch it stopped in; the points inside the epochs
before the stop are not kept. See
[Continue a stopped run](../user-guide/training/checkpoints-and-early-stopping.md#continue-a-stopped-run).

- Over the dashboard the mouse wheel scrolls it, charts included; hold
  **Ctrl** and turn the wheel to zoom a chart (over an axis: that axis only).
  With **Auto scale** on the value axis follows the data, so Ctrl + wheel
  zooms the epochs; turn Auto scale off to zoom the values too.
  Drag pans, right-drag zooms to a box, double-click fits.
- **View** holds Auto scale, Follow current epoch with the **Epoch window**
  (the epochs shown while following, 3 to 50), Log loss axis, Smooth curves
  with the **Smooth window** (the points in the moving average, 2 to 50),
  and each chart in a window of its own. The two windows are typed numbers
  with - and + steps; a value outside the range is brought into it.
- In a chart's own window the wheel zooms, and the same options sit in its
  toolbar.

### A graph with several losses

A graph that trains on several losses (see
[Several losses](../user-guide/training/losses-and-optimizers.md#several-losses))
shows the total it trains on and each loss beside it. A graph with one loss
shows the dashboard as above.

- **Cards**: **Total loss** first, with the sum it is made of under its value
  ("1 × L1 Loss · audio + 0.1 × MSE · durations"; its best epoch is in the
  hover), then a card per loss with that loss's own value (not times its
  weight) and what it averages over: "over real frames only" (a padded audio
  target), "over real tokens only" (a padded text target such as the
  durations), "over each clip's own samples" (the clean clips of a model that
  takes noise out) or "over every row". The validation card is the total's.
- **Loss chart**: the total in the training-loss colour and each loss in a
  colour of its own; training lines are solid and validation lines dashed.
  The card's line reads "training and validation, each loss and the total".
- **Chips**: beside **Loss** in the Charts row, **Total** and one chip per
  loss show or hide that group of lines. Whether each loss starts shown is
  **Show each loss** in **Preferences > Training**.
- **Statistics**: rows **Total train** and **Total val**, then each loss's
  train and val rows.
- **Metrics (CSV)**: the total stays in `TrainLoss` and `ValLoss`; each loss
  adds `<label>_train_loss` and `<label>_val_loss`, the label in lower case
  with every other character an underscore (`mse_durations_val_loss`).
- A run continued with **Train > Resume a run...** draws each loss's earlier
  epochs too.

## Runs

**Runs** lists the training runs that ended in this session, the best held-out
test result first (then the validation result and loss, then the time; hover
the title). Runs judged by the same measure stand together. A checkpoint loaded for testing is not a run and has no row.

- The key columns: **Run** (when it ended and the dataset; hover for the run
  id), **Result** (Completed, Early stopped, Stopped or Failed; hover for the
  status code), **Best val loss** and **Best val acc** (hover for the epoch),
  **Test acc** (hover for the test loss and rows), **Epochs** ("7 of 10" when
  it ended early), **Time** and **Device** (CPU, CUDA, OpenCL or oneAPI;
  "(fallback)" when the chosen device failed its check; hover for the device
  name and backend). A run that counts no right answers has no accuracy there:
  one with a measure of its own (time to event, clean sound, matching pairs)
  shows that, and one of numbers says why when you hover the cell.
- **All columns** adds the other 20: the run id, the domain, sequence
  batches, the split and its rows, each role's source, origin and label, the
  partition and whether it matches the top run's (runs on different
  partitions are not directly comparable), the role checks, the model and
  architecture, batch size, learning rate, the best epochs, the test loss,
  the best-checkpoint setting, the early-stopping patience and the
  checkpoint. **Key columns** goes back.
- The table has its own height: up to five rows show, more scroll inside
  it. It scrolls sideways when the columns do not fit; the Run column stays.
- **Export** saves the metrics or the runs as CSV; **Clear runs...** empties
  the table after asking.

## Exports and clearing

Each export asks where to save (the project's `exports` folder at first) and
then says where it saved, or why it could not, under the menu you used.

- **Metrics (CSV)**: the loss, accuracy and metric points of the run on the
  charts (with several losses, each loss's too).
- **Runs (CSV)**: every run in the Runs table with all its columns, plus when
  it ended, the epochs that ran and its device.
- **Clear all...** clears the run's charts, cards and metrics from the
  dashboard; the Runs table and the trained model stay. **Clear runs...**
  removes the rows of the Runs table; the charts and the model stay. Both
  ask first.

## Changes

- Changed in 1.0.8: the *Waiting for the GPU* state, **Export runs (CSV)...**,
  and the **Key columns** / **All columns** views of the Runs table.
- Changed in 1.0.8: **Waited for data**, and runs on part of the rows are
  marked as tries.

## Related

- [Train a model and watch it](../user-guide/training/train-and-watch.md)
- [Checkpoints, early stopping and resume](../user-guide/training/checkpoints-and-early-stopping.md)
- [The Studio Debugger](../user-guide/training/studio-debugger.md)
- [The Studio bar](toolbar.md)
