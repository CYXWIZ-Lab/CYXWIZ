---
title: Normalize from the training rows
description: Let Normalize measure its mean and std on the training part of the split at the start of every run, keep them with the trained model, and test with the same values.
type: how-to
area: training
audience: user
status: stable
since: 1.0.8
owner: training
last_reviewed: 2026-12-19
related:
  - ../../reference/nodes/preprocessing/normalize.md
  - ../data-studio/profile.md
  - ../evaluation/test-a-trained-model.md
  - checkpoints-and-early-stopping.md
---

Use this when the model's inputs should centre at 0 with spread 1 and you
do not want to type the numbers. **Normalize** then measures the mean and
standard deviation itself, on the training part of the Data Split only, so
the validation and test rows never shape them.

## Set it up

1. Select the **Normalize** node. New Normalize nodes on tables and
   images already have **Statistics: From the training rows**; on an older
   graph, pick it. (On an audio graph a new Normalize starts at **Per bin**
   instead.)
2. Choose **Per**:
   - **One value**: one mean and std over every value (tables and
     images).
   - **Each channel**: one pair for each image channel (R, G, B, or the
     channels after Grayscale or Image Edges). Images only.
   - **Each column**: one pair for each feature column of a table. Tables
     only. A new Normalize on a graph that trains on a table starts here.
3. Train (F5). Before the first epoch the run measures the values on the
   training part, logs them (*Normalize measured on 20000 training images of
   25000*) and gives the same values to the validation and test batches.

Properties shows, under Per, what the last run used:

```
USED BY THE LAST RUN
R   mean 0.4884 · std 0.2527
G   mean 0.4550 · std 0.2459
B   mean 0.4171 · std 0.2485
from 20,000 training images of 25,000 · run of 2026-12-10 14:02
```

On a table with **Each column** there is one row per feature column, by
its name.

Before the first run it reads *Not measured yet: the first run measures
them before training starts (a few seconds per 10,000 images).*

## What is measured

- **Images:** the prepared images (after the Resize and the steps done
  once), the same figures as Data Studio's Channel statistics. When an
  image step runs on each batch, the run reads the training images as
  validation sees them (no random step) and measures those.
- **Tables:** the feature values of the training rows, as the batches
  carry them before Normalize: pooled into one pair (**One value**), or
  one pair per column (**Each column**).
- **Audio** is refused: measuring every value would count each clip's
  padding. Use **Per bin** (measured on the training clips' own frames,
  after a feature node) or **Per clip**
  ([Audio](audio.md#scale-the-features)).
- A Data Split, a Quality node's rejects and unreadable files count as in
  training: only the Train part is measured.

## Tables with columns in different units

When a table mixes units, for example 0/1 flags beside counts in the
thousands, one mean and std for every value is set by the widest columns:
the narrow columns end up near 0 and the model hardly sees them. **Each
column** gives every column its own mean and std, so each one is centred at
0 with a spread of 1, as scikit-learn's `StandardScaler` does.

- A column that holds one value in the training rows (std 0) is divided
  by 1 and becomes 0, the `StandardScaler` rule.
- With **One value** on a table whose column spreads differ more than 100
  times (the largest column std over the smallest, constant columns left
  out), a note names the narrowest and widest columns and points to
  **Each column**. The run start logs it and Properties shows it under
  the values; **Compile** shows it too when it can look at the training
  table (the look described under *Columns that share one range* below).
  The run goes on; it is a note, not an error.
- On a table of more than 12 columns, Properties lists the first 12 with
  *and K more columns*; **Show all** opens every column in a scrolled
  list.
- **Each column** needs the same feature columns, in the same order, when
  the model is tested or trained further: a table whose columns are
  renamed or reordered is refused, naming the first column that differs.

### Columns that share one range

Some tables hold many columns in one range: an image kept as a table, one
column per pixel (a CSV of handwritten digits, for example), or many
scores that already lie within 0..1. There **One value** is the right
choice: one mean and std fits them all, while a column that is almost
always the same (a border pixel that is almost always 0) has a tiny std,
so **Each column** would turn a rare value there into a very large one.
The Engine treats a table this way when it has at least 16 feature columns
and every one holds whole numbers from 0 to 255, or every one lies within
0..1. The feature columns are the table's number columns, less:

- the Label column, when one is chosen; with Label **(none)** (a run that
  needs no label) every number column counts;
- the Event column, when a time-to-event loss such as Cox Loss is on the
  graph;
- the columns whose role is **id**, **group**, **weight** or **ignore**.

The Engine looks at a bounded sample of the training table (at most
1,000,000 values, spread evenly over the rows), the same one **Compile**
reads. It can look when the table is loaded, in memory or on disk, and a
chosen Label column is in the table. A table kept on disk (Parquet) is
read in up to 16 slices of rows spread evenly over the whole file, the
last ending at its last row; only the pages that hold a slice are
unpacked, and a file where that would mean unpacking more than 64 MB is
read in fewer slices, never fewer than 4 (a wide file then unpacks what 4
slices take). Each column's lowest and highest value come from
the file's own statistics, so a rare value in the rows not read still
counts.

When steps before the Data Split make the training table (a Column
Filter, an SQL Query), the Engine looks at the table their last run made
(**Execute Pipeline** on the canvas, or the run a training start, a
Smoke Run, the Debugger, a checkpoint test or a Plot makes of them),
while it is current. A step edited, a Data Input
reloaded or that table released since the run leaves nothing to look at
until the steps run again. The run's table is matched to the steps'
settings and the Data Inputs' tables only, not to other files a step
reads by path (a lookup or join file, an extension that reads from
disk): when such a file changes, the note and the new Normalize's
default still follow the last run until that step runs again.

When Data Studio's **Profile** has profiled the loaded table, the Engine
reads each column's lowest and highest value, mean and std from that
profile (every row) instead of a sample, while that table is still the
one loaded. Whole numbers come from the column's type: a decimal column
within 0..255 does not say whether it holds whole numbers, so unless
every column lies within 0..1 the Engine reads the sample instead. A
column with texts marked as missing is left to the sample too.

- A new Normalize on such a table stays at **One value**. When the Engine
  cannot look (the Data Input not loaded yet, a Label column the table
  lacks), nothing is known: the Normalize starts at **Each column** like
  any table, and the run start's note says that **One value** fits. A new
  Normalize never reads a file itself: a table on disk is known once the
  canvas's background compile (a moment after each change) has looked at
  it or Data Studio's **Profile** has profiled it. **Compile** from the
  menu, a training start and the Debugger do not read the file for this
  either: they use what those two found.
- **One value** on such a table gets no spread note.
- **Each column** on such a table gets a note, at the run start and in
  **Compile**, that **One value** scales them all by one mean and std.
  **Compile** gives it beside the graph's other issues, so a graph still
  being built gets it too.
- It is all or nothing: one other feature column makes the table mixed.
  An id or row index left in the table without a role (1, 2, 3, ... past
  255) is such a column. Give it a role (**id**, or **ignore**) in the
  Data Input's column roles, or remove it, so it is not a feature.
- Fewer than 16 columns never count: a small table of whole numbers (an
  age beside 0/1 flags) is columns in other units.
- The [Standard Scaler](../../reference/nodes/preprocessing/standard-scaler.md) node does the same scaling as a table step,
  fitted on the training rows; **Each column** does it inside Normalize,
  measured on the training part at every run and kept with the model.

## Kept with the trained model

The values are saved with the model's other settings, in every checkpoint
and in the `.cyxmodel`.

- **Run Test**, a supplied test file and a model loaded from a checkpoint
  use the model's values. The test rows are never measured.
- **Training again measures again**: a change to the split or to the steps
  before Normalize changes the values at the next run.
- A model trained with typed values cannot be tested on a graph whose
  Normalize measures from the training rows: train it again, or set the
  Normalize back to the typed values it trained with.

## Typed values

**Same for every channel**, **Per channel** and **ImageNet** keep typed
numbers: they stay fixed until you type or measure new ones (Data
Studio's **Use in Normalize** measures the training images of the split
and types them in). A graph saved before this choice existed keeps its
typed mean and std.

## Limits

- Properties shows the values of the model trained in this session. After
  the Engine restarts it reads *Not measured yet* until the next run, even
  when a checkpoint keeps them; Run Test from the checkpoint still uses
  them.
- **Each channel** needs images; on other data, choose **One value**.
- **Each column** needs a table: **Compile** refuses it on images, audio,
  text and time series (*Per: Each column needs a table (one mean and std
  per feature column): this graph's data is images. Choose Per: One value
  or Each channel.*). A model tested on rows with another number of feature
  columns is refused in words.
- A graph saved before **Each column** existed keeps its **Per**.
- Some data cannot be measured from its training rows: sparse features
  and sequence batches of tokens. **Compile**
  refuses such a graph on the Normalize node: *Normalize cannot measure
  this data's training rows (sparse features): choose Statistics: Same for
  every channel and type the mean and std*. Data whose batches cannot be
  read back row by row (a Parquet file split by a partition column, data
  loaded the old way) is only known when the run starts: training stops
  before the first epoch with the same words. It never trains on 0 and 1.

See also: [Normalize](../../reference/nodes/preprocessing/normalize.md),
[Profile a dataset](../data-studio/profile.md#set-normalize-from-the-channel-statistics),
[Test a trained model](../evaluation/test-a-trained-model.md).
