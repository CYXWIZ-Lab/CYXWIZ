---
title: Checkpoints, early stopping and resume
description: Keep the best model of a run, stop when validation stops improving, find the checkpoint files, and continue training from a checkpoint.
type: how-to
area: training
audience: user
status: stable
since: 1.0.7
owner: training
last_reviewed: 2026-12-31
related:
  - train-and-watch.md
  - start-from-pretrained-weights.md
  - ../../main-window/training-dashboard.md
  - ../../concepts/seeds-and-reproducibility.md
---

Use this when you want a run to keep its best model rather than its last
one, to stop by itself once the model stops improving, or to continue
training a model you trained before. All three are set on the graph's
**Data Loader** node, on the **Checkpoints** tab of its dialog
(double-click the node, or **Open Dialog...** in Properties).

## How the best checkpoint works

During a run the Engine measures the validation loss every **Validate
every** epochs (Data Loader, **Training** tab; the last epoch always
validates). Each time the validation loss is lower than every value before
it, the Engine saves the run's **best** checkpoint (the weights, the
optimizer's state and the learning rate schedule of that epoch), replacing
the previous one.

When the run finishes or stops early, the Engine loads the best checkpoint
back: the weights, the optimizer and the schedule. That model is the **active model**: Run Test (F8),
export and the Model window use it, and the Training Dashboard names it
("the best validation checkpoint, epoch 3 (validation loss 0.5120, ...)").
So a run that overfits after epoch 3 still leaves you the epoch-3 model.

Saving a checkpoint reads model and optimizer tensors back to the host for
the files. Runtime traces label these reads as `checkpoint_output`, with
separate model and optimizer entries. GPU training can continue on the
selected device after these reads.

Limits:

- The best checkpoint needs validation rows. With no validation part in the
  Data Split, no checkpoint is written and the active model is the final
  state of the run.
- When you **Stop** a run, the best checkpoint is kept on disk but not
  loaded back: the active model is the model as it was when you stopped.
- A run keeps one best checkpoint, `best-<epoch>` (for example `best-0003`).
  Its resume checkpoints are kept beside it (see [Continue a stopped
  run](#continue-a-stopped-run)).

## Keep the best model of a run

1. Double-click the graph's **Data Loader** and open the **Checkpoints**
   tab.
2. Check **Save the best validation checkpoint** (on by default).
3. Make sure the Data Split gives a validation part (its validation share
   above 0).
4. Click **Apply**, then **Train** (F5).

## Stop when validation stops improving

Early stopping ends a run before its last epoch when the validation loss
has not improved for a number of validation checks in a row.

1. On the Data Loader's **Checkpoints** tab, set **Early stop patience**:
   the number of validation checks without a new best validation loss
   before the run stops. The default is 5; 0 turns early stopping off.
2. Click **Apply** and train.

With **Validate every** at 1, patience counts epochs. With **Validate
every** at 2, a patience of 3 means three checks, that is six epochs.

When it triggers, the run ends after that epoch. The Training Dashboard
reads *Early stopped*, "Stopped early: the validation loss did not improve
for 3 epochs.", and Run details shows the stop code
`validation_loss_plateau_patience_3`. The epoch line keeps the plan, for
example "7 of 10 epochs". An early stop is a controlled end, not a failure:
the best checkpoint is loaded back as for a finished run.

A time-to-event run is judged by its C-index instead: the best checkpoint
is the epoch with the highest validation C-index, patience counts the checks
without a new best one, and the stop code is
`validation_c_index_plateau_patience_3`. After each validation the Console
says which epoch leads: `Best so far: epoch 21, val_c_index=0.731`.
A [noise removal run](remove-noise.md) is judged the same way by its SI-SDR
gain, with the stop code `validation_si_sdr_gain_plateau_patience_3`.

A graph with a **Pair Metrics** node over every pair of the part is judged by its
equal error rate in the same way: the lowest validation rate is the best epoch, and
the stop code is `validation_eer_plateau_patience_3`. The best checkpoint also keeps
the threshold and the scores of the Test pairs. See [Tell people apart by
voice](tell-people-apart-by-voice.md).

A graph with a **Matching Pairs Loss** is judged by its
[mean recall](recall-of-matching-pairs.md) over the validation rows: the highest is
the best epoch, and the stop code is `validation_mean_recall_plateau_patience_3`.

A plugin can also end a run early; Run details then shows
`plugin_requested_early_stop`.

To lower the learning rate when the validation loss stalls, instead of
stopping, use the **Reduce LR** scheduler node; see
[Learning-rate schedulers](../../reference/nodes/categories/training.md#learning-rate-schedulers).

## Stop after a number of steps or minutes

Two settings of the **Data Loader** end a run before its **Epochs** do. Both
are 0 (off) unless you set them, and the first of the three a run reaches ends
it.

| Setting | The run ends |
| --- | --- |
| **Stop after steps** | after so many optimizer steps, counted from the start of the run |
| **Stop after minutes** | at the first finished optimizer step after so many minutes of training |

The run ends in order, as it does after its last epoch:

- With **Gradient accumulation** above 1 it ends when an optimizer step is
  finished, so no batch's gradients are lost.
- An epoch it ends in the middle of is validated, counts for the best
  checkpoint, and is a point on the curves. It does not count as a check for
  **Early stop patience**, nor for a scheduler that moves once an epoch: both
  count whole epochs.
- The best checkpoint is loaded back, and a resume checkpoint holds the step it
  ended on.
- The optimizer's learning rate schedule (`one_cycle`, `warmup_cosine` ...) is
  laid over the steps the run will train, so with **Stop after steps** it
  reaches its end when the run does. It cannot know where **Stop after minutes**
  will end the run: Compile says so.

The Training Dashboard says why it ended ("it trained the 5000 optimizer steps
of Stop after steps"), and Run details shows the stop code
`stop_after_steps_5000` or `stop_after_minutes_30`.

**What the minutes count.** Training from the first epoch on: its batches, its
validations, its checkpoints and its generation previews. They do not count the
time before the first epoch (reading the data, waiting for the GPU), the time a
run stands paused or held at a Studio Debugger breakpoint, nor the test after
the last epoch. A checkpoint keeps the minutes trained, so a resumed run goes on
counting. One saved by an earlier version holds none: the count then starts at
the resume.

To train such a run further, raise the setting (or set it to 0) and
[resume it](#continue-a-stopped-run): it goes on from the step it ended on, as
if it had not ended there. While the setting is what it was, the run is
complete, and the resume list says so. One case cannot go on: a schedule of the
optimizer that was laid over **Stop after steps** has ended with it, so another
number of steps is refused by name. A scheduler node keeps its own length and
does go on.

## Where the checkpoint files are

| Setting | Checkpoints go to |
| --- | --- |
| **Checkpoint folder** empty, a project open | `<project>/checkpoints/<run>/` |
| **Checkpoint folder** empty, no project | `.cyxwiz/checkpoints/<run>/` in the folder the Engine was started from |
| **Checkpoint folder** set | `<folder>/<run>/` |

Give **Checkpoint folder** as a full path: training reads a relative
folder from the folder the Engine was started from, not from the project.

`<run>` is the run's id, `train-` followed by a number, for example
`train-1791984271862`. Run details in the Training Dashboard shows the
checkpoint's epoch, step and path.

The run folder holds the best checkpoint (`best-0003`) and the resume
checkpoints (`resume-0004-0000000`: continue at epoch 4, batch 0). Each
holds the weights, the optimizer's state, the schedule, the seeds, where the
run is, and how it read its data; the files are listed in
[Checkpoints](../../reference/user-files.md#checkpoints).

## Continue a stopped run

Each run writes a resume checkpoint in its folder at every epoch end
(`checkpoints/<run>/resume-<next epoch>-0000000`, beside its
`best-<epoch>`): the weights, the optimizer, the learning rate schedule, the
seeds and where the run is. The Data Loader's **Keep resume checkpoints**
(Properties, or the **Checkpoints** tab of its dialog; 0 to 100, default 1)
says how many the run keeps; 0 keeps none. A new Data Loader starts with
**Preferences > Training > Resume checkpoints**.

In a long epoch the run also writes one inside it, every 15 minutes
(**Checkpoint every (minutes)**, 0 to 1440; 0 = only at epoch ends), at the
next finished optimizer step, so a crash or a power cut costs minutes, not
the epoch. The next checkpoint replaces it: it comes on top of those **Keep
resume checkpoints** counts. A graph saved before this setting existed gets
the 15 minutes too.

**Stop and keep a checkpoint** (beside **Stop**) also keeps one at the batch
the run is on. With **Gradient accumulation** above 1, a stop between two
optimizer steps first trains the batches that step still needs (no checkpoint
can hold gradients that are not in the weights yet), then saves and stops.
**Stop** pressed after it ends the run at once: the log and the run's trace
say that no checkpoint holds that batch, and the run continues from its
newest resume checkpoint. A stop at a Studio Debugger breakpoint trains the
batch it holds and keeps it. A stop while a generation preview runs after an
epoch keeps that whole epoch.

1. In the Studio, open the graph the run trained.
2. Choose **Train > Resume a run...**. The window lists the resume
   checkpoints the runs in the graph's checkpoint folder kept, newest first
   (a run that keeps more than one, **Keep resume checkpoints** above 1, has
   a row for each): **Run**, **Continues at** ("start of epoch 4", or
   "epoch 3, after batch 412" for a run stopped with a checkpoint),
   **Saved (UTC)** and **Exact**. The menu item and **Resume** are greyed
   out, with the reason on hover, while a training or a reinforcement
   learning run is running. For a reinforcement learning graph the window
   lists that graph's runs instead: see
   [Checkpoints](../../usage/rl_training.md#checkpoints-go-on-with-a-run-and-keep-its-best-policy).
3. Select a row, then select **Resume**. The run continues in its own folder
   up to the Data Loader's **Epochs**, and the Training Dashboard's curves
   go on from the epoch it stopped in. The Dashboard's header says the run
   was resumed and whether exactly, and its time is the resumed part's
   ("All 4 epochs (resumed after epoch 2; epochs 3-4 in 14s)"). If the run
   does not start (the compile report refuses it, its data does not load, or
   you cancel the memory question), nothing is kept: the next **Train**
   starts a new run, and you pick the checkpoint again to continue it.

A run continued from a checkpoint that is not its folder's newest (a run that
keeps several, resumed from an older one) takes another course from there.
Before it trains, the folder's later resume checkpoints, and its bests after
that point that the checkpoint does not name, are renamed `older-<name>`
(`older-best-0006`, `older-resume-0007-0000000`; `older-2-...` when that name
is taken): they are kept for you, and no longer listed or used. The
continued run then writes its own checkpoints and ends on its own best.

- **Exact**: the run continues as if it had never stopped, on the device type
  it trained on (hover for it). **Not exact** says why: the run recorded no
  model seed, or its data order does not replay. On another device type a
  run continues, but not exactly.
- **Can't resume** (a dim row; hover or select it for the reason) means this
  graph cannot continue it: "the checkpoint belongs to a different graph" (a
  layer, a link or a data step changed), another batch size or gradient
  accumulation, a learning rate schedule laid over the epochs with other
  Epochs, or Epochs that do not go past the checkpoint ("raise Epochs to
  continue it"). Moving nodes, and Epochs raised under a constant rate or a
  scheduler node, do not stop a resume; more epochs are noted in the line
  under the table.
- What counts as a different graph: a node added or removed, a link, a
  node's name, or a setting that changes what the run reads or computes (a
  layer, a loss, a tokenizer setting, a Data Input's file, its columns, a CSV
  file's header or rows to skip). What a Data Input's **Apply** writes when
  its data loads does not: the name the loaded data gets, the rows and
  columns it found, settings filled in at their defaults, settings of
  another kind of data (a text column on a table), a CSV setting on a JSON
  Lines or Parquet file, and **JSON Lines** on a `.jsonl` file (it is read as
  JSON Lines either way). So a graph opened from its unchanged file resumes
  a run of it, whether or not its data is loaded yet. A checkpoint saved
  before this rule is matched by the graph it keeps (`graph.cyxgraph`), so
  it resumes from the unchanged file too.
- The data files, the Data Split's parts, the optimizer and the loss are
  checked when the run starts. A difference ends the run before it trains,
  and the Training Dashboard says "Not resumed:" with the reason (see
  [what a resumed run needs](../../concepts/seeds-and-reproducibility.md#what-a-resumed-run-needs)).
  A changed setting is named first ("the learning rate is 0.02; the
  checkpoint's run trained with 0.05"); "the checkpoint belongs to a
  different graph" is the reason only when no named setting changed.
- A table whose number columns were renamed, moved, added or removed is refused
  by the first that differs, also when it has no file: a model knows them by
  their place.
- A folder of images or recordings is checked by the files the run read
  from it. A checkpoint saved before the Engine recorded them cannot
  continue a run that reads a folder: start the run again, or, for images,
  warm start from the checkpoint to keep its weights.
- A resumed run does not use the Data Loader's **Start from**: the checkpoint
  holds the weights.
- A run whose target is padded (a paired speech set's durations or audio,
  see [Padded targets](losses-and-optimizers.md#padded-targets)) keeps in
  the checkpoint how many real values the epoch had counted: the resumed
  epoch's loss, MAE and RMSE are the uninterrupted run's.
- A graph with [several losses](losses-and-optimizers.md#several-losses)
  keeps every loss's sums in the checkpoint, so a run resumed inside an
  epoch ends with the uninterrupted run's total, and each loss's figures
  per epoch, which the Training Dashboard draws again beside the total's.
  Its resume names a changed
  loss ("the loss 'L1' has weight 0.2; the checkpoint's run trained with
  0.1") or a changed count of losses ("this graph has 2 losses; the
  checkpoint's run trained with 1").
- **Details** shows the checkpoint, its folder, the device it trained on,
  the planned epochs and the run's best so far.

## Continue training from a checkpoint

To train a model you trained before on new settings or data, start a new run
from its checkpoint (a warm start):

1. On the Data Loader's **Checkpoints** tab, set **Start from** to **A
   checkpoint of an earlier run**.
2. Click **Browse...** and pick the checkpoint folder, for example
   `checkpoints/train-1791984271862/best-0007` in the project (or the
   run's folder, which uses its best).
3. Click **Apply** and train.

When you select a run folder, the Engine uses the same best checkpoint for
fitted preprocessing statistics and weights. A newer best saved during setup
won't replace that selection. Keep the selected checkpoint in place until
training starts. If its weights disappear or fail verification, the run stops.

Every layer starts from the checkpoint's weights and keeps training on this
run's data. The optimizer, the learning-rate schedule, the epochs and the
random seed start fresh, so the run is a new run, not the old one
continued. Layer names and shapes, for a language model the tokenizer, and
for recordings the features (their sample rate and length and the feature
node's settings) must match the checkpoint, or the run stops with the reason
and the model is left untouched. The new run's checkpoints record the folder they started
from.

**Start from** can also be **A weights file** (a PyTorch `.pth` / `.pt`
state-dict or a `.safetensors` file); see
[Start from pretrained weights](start-from-pretrained-weights.md). Use one
of the two, not both.

## Test a checkpoint without training

With the graph the checkpoint was trained with open and its Data Inputs
applied, choose **Train > Test > Load Checkpoint for Testing...** and pick
the checkpoint folder (a best or a resume checkpoint) or the run's folder
(its best). A checkpoint from an older Engine (a `best` folder with a
`metadata.json`) opens read only. It loads the weights into the
graph's model for testing; it refuses while a training or testing task
runs. The Training Dashboard then
reads *Model loaded*; a loaded checkpoint is not a run and gets no row in
Runs. Then run **Train > Test > Run Test** (F8).

## Changes

- Changed in 1.0.8: a run can end after a number of steps or minutes.
- Changed in 1.0.8: **Start from** offers **A weights file**.
- Changed in 1.0.8: a run keeps resume checkpoints and continues with
  **Train > Resume a run...**; the best checkpoint keeps the optimizer and
  the schedule too.

## Related

- [Train a model and watch it](train-and-watch.md)
- [Start from pretrained weights](start-from-pretrained-weights.md)
- [Training Dashboard](../../main-window/training-dashboard.md)
- [Seeds and reproducibility](../../concepts/seeds-and-reproducibility.md)
