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
  out), the run start logs a note naming the narrowest and widest columns
  and pointing to **Each column**, and Properties shows it under the
  values. The run goes on; it is a note, not an error.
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
