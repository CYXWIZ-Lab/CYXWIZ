---
title: Data Split and Data Loader dialogs
description: The dialogs that cut the data into train, validation and test parts and set how training reads it in batches.
type: reference
area: graph-editor
audience: user
status: stable
since: 1.0.7
owner: graph-editor
last_reviewed: 2026-12-31
related:
  - node-dialogs.md
  - ../user-guide/training/checkpoints-and-early-stopping.md
  - ../user-guide/training/generation-previews.md
redirect_from: []
---

The **Data Split** and **Data Loader** nodes sit between the data and the
model: the split decides which rows train, validate and test the model, the
loader how training reads them. The buttons every dialog shares are in
[Node dialogs](node-dialogs.md).

## Data Split

| Part | What it shows or sets |
| --- | --- |
| The bar | The three parts with their rows from the graph's data (*train 80% about 42,145, val 5,268, test 5,268*) |
| **Train**, **Validation**, **Test** | The three shares and their sum; Apply scales them to 1.00 |
| **Shuffle** | On (default): the rows are shuffled before they are cut into the three parts. Off: they are cut in file order (Train first, then Validation, then Test); a time series is always cut in time order. The Data Loader's Shuffle only orders each epoch's batches and never moves a row from one part to another |
| **Seed** | The shuffled order the parts are cut from: the same seed gives the same parts |
| **Stratified: keep each class's share in every part** | Keeps each class's share in every part. With a regression loss (MSE, L1, Smooth L1, Huber) it keeps the share of each quantile bin of the target instead: the training rows' targets are sorted and cut into 10 bins of equal rows (one bin per 10 rows under 100 rows; over 1,000,000 rows the bin edges come from every n-th row, at most 1,000,000), and each bin is split on its own. A graph that learns no label of a table without a Label column has no shares to keep: Compile says so, and the rows are divided by the seed alone |
| *From the graph* | The dataset and its samples, with **Refresh from graph** |
| **Details** | The resolved manifest: origins, schemas, policy, source ids, leakage checks |

A table in memory and the same table on disk give the same parts. A graph
without a Data Split is split by the same rule at 80 / 10 / 10 with seed 42,
shuffled. A split that cannot be made (a stratified split over a label with
empty cells, for example) stops the run with the reason.

### Keep rows together

Rows that belong together can be kept in one part: all recordings of a speaker,
all visits of a patient, all rows of a day. The model is then tested on ones it
has never met. Choose the column under **Keep together** in the Data Split's
Properties, or give the column the use **Group** on the Data Input. The column can
be a pin of the Data Loader as well.

- Each group goes to the part furthest below its share of the rows. With few
  groups the shares can differ from the ones you set: Compile says so past 5
  points.
- **Stratified** does not apply: the parts are not cut by class.
- Compile refuses fewer groups than parts, and cross-validation with such a
  column. A row without a value in the column is refused too: fill it, or leave
  the row out with a Row Filter.
- A table on disk is split the same way as the same table in memory.

An old graph using Data Boundary v1 shows a caution and **Migrate graph to
Dataset v2**. The split the model trained with is kept with the model and
its checkpoints, so a test reads the part it never saw; see
[Test a trained model](../user-guide/evaluation/test-a-trained-model.md).

## Data Loader

The Data Loader is the one place batching is set. Eight tabs:

| Tab | What it sets |
| --- | --- |
| **Pins** | The columns the model uses, a pin each: name, type, column, how shorter rows are filled, where longer ones are cut, order; see [Pins](#pins) |
| **See a batch** | Nothing: it shows the rows of a batch as a run reads them; see [See a batch](#see-a-batch) |
| **Training** | Epochs, stop after a number of steps or minutes, validate every, batch size (with about how many batches an epoch has), rows to use, batches an epoch, batch size to validate, seed, model seed, shuffle, drop the last short batch |
| **Batches** | Gradient accumulation, prefetch, count by rows or by length, similar lengths together, rows per class, views of a row |
| **Balance** | Class balancing for training batches: mode, target per class, seed; or a weight column that says how often each row is drawn |
| **Checkpoints** | Best validation checkpoint, early stop patience, checkpoint folder, keep resume checkpoints, start from an earlier checkpoint; see [Checkpoints, early stopping and resume](../user-guide/training/checkpoints-and-early-stopping.md) |
| **Generation** | Samples a language model writes during training: prompts, chat template, stop texts, decoding, when; see [Generation previews](../user-guide/training/generation-previews.md) |
| **Advanced** | Worker threads, pin memory, report interval, and how long the last run waited for data |

A setting that does nothing for the data at hand is dimmed, and the line under
it says why: *Similar lengths together* when every row has one size, *Rows per
class* when the rows have no classes, *Views of a row* when no step of the
graph changes a row at random.

Nothing changes in the graph until **Apply** or **OK**. A setting you did not
touch is not written, so an old graph stays as it was saved. **Cancel** drops
what was not applied.

### Pins

A Data Loader gives one pin for each column a model uses. The data says the
type of the pin; the wire says what it is for: an input of the model, or an
answer for the loss.

| Type | What a row holds |
| --- | --- |
| **Numbers** | One number a column. All number columns share a pin |
| **Category** | One of a few values |
| **Text** | A text, turned into tokens |
| **Number list** | Several numbers in one cell |
| **Picture** | A picture file |
| **Sound** | A recording |

A plugin can add a type.

The type of the label's pin comes from the loss: *Category* when it learns
classes, *Numbers* when it learns values. The Weight column and the further
targets of a loss are never inputs, so **Data** leaves them out.

| Column of the table | What it shows or sets |
| --- | --- |
| **use** | On: the pin is there. Taking it off removes the pin and its wires. A tick on a column that is not used yet gives it a pin |
| **pin** | The name on the canvas |
| **type** | How the column is read. A type that cannot read the cells is off in the list, with the reason |
| **column** | The column the pin reads, or the label column chosen on the Data Input. When the loss reads more columns with the label (several targets, or a time and its event), the label's pin names them all |
| **stored as** | The number type of the values in a batch |
| **in a batch** | The shape, with the batch size set now |
| **shorter rows** | How a row with fewer steps than its batch's longest is filled up |
| **cut after** | The steps kept of a longer row; *never* keeps all |
| **wired to** | The nodes it goes to, or *nothing yet*; the hover names their pins |
| the arrows | The order of the pins on the canvas |

The list is saved with the graph. A wire belongs to its pin, not to a place:
it stays when the list is ordered again, when a pin is added and when a pin
gets another name. Undo puts a removed pin and its wires back.

A pin may go to the model and to a loss's **Targets** at the same time. The model
then learns to give that input back, and the run needs no label: see [Train a model
to give its own input back](../user-guide/training/learn-the-input-itself.md). Rows
with a length of their own, texts and sounds, cannot be their own answer.

Every wired pin trains: a run reads the columns of the wired pins and no
others, so a pin nothing is wired to costs nothing. A graph can read several
inputs and learn several answers of one table, with a loss for each answer.
Values and characters are numbered on the training rows, and kept with the
model.

**Match to the data again** fits the list to data that has changed. It first
lists what it would do, and does it when you choose **Match them**. A pin
that is wired is never removed this way: when its column is gone, the row and
Compile say so.

A graph saved before pins could be chosen has **Data** and **Labels**, and
trains as before. For a table of recordings and their texts, see
[Speech data](../user-guide/training/speech-data.md#the-data-loaders-pins). Properties
shows the same list, without the columns that need a wide window.

### Pictures beside other columns

A table can name a picture file in each row, beside a caption, numbers or a
class. Give that column a pin of type **Picture**: one batch then has the
pictures and the other columns of the same rows.

- A name without a drive or folder of its own is looked for beside the table's
  file: `pictures/001.png` is in the folder `pictures` next to the CSV.
  Where that file is not known, the table must give whole paths. The same holds
  for a table that Run Test reads.
- The same file may be in many rows, with its name written in any way. It is read once.
- The steps for pictures go **after the pin**, before the first layer: a
  **Resize** first (pictures of one batch need one size), then any crop, flip,
  color or filter step and **Normalize**. They change only what that pin gives.
- Steps that change a picture at random do so on the Train rows, with a new draw
  each epoch. Two Picture pins of a graph get the same draws for a row in the
  random steps they share, so a picture and its mask are cropped and flipped alike,
  also when one of them has a noise step more.
- A picture can be the answer too. Wire its pin to the **Targets** of a loss that
  compares numbers, such as MSE Loss, and end the model on pictures of the same
  size: a Conv2D with as many filters as the answer has channels, and no Flatten.
- **MixUp** and **CutMix** mix the classes too, so they need a folder of
  pictures with classes.
- Each picture is read once, at its Resize size, when the run starts, and kept in
  the project's `cache/images`. Compile reads none. It says when a picture is in
  more than one part of the split, because the scores would then be of pictures
  the model has learned. To keep the rows of a picture in one part, choose its column
  under **Keep together** of the Data Split.
- An empty cell is a missing value like any other. A file that is not there, or
  is damaged, leaves its rows out of their part: the Console gives the number and
  the first name.

A run resumed after a picture's file has changed is refused, as with a changed
table. A graph with a Picture pin trains on this computer: a Server Node refuses
it at Compile.

The example `examples/cyxgraph/pictures_and_texts/` learns which caption belongs
to which picture.

### Sounds beside other columns

A table can name a sound file in each row in the same way, beside a text, a
speaker or numbers. Give that column a pin of type **Sound**.

- A name is looked for as a picture's is. It may leave out the extension:
  `LJ001-0001` finds `LJ001-0001.wav`, `.flac` or `.mp3`.
- Put a **feature node** (Mel Spectrogram, Spectrogram, MFCC, Kaldi Filterbank or
  Chroma) after the pin, then **Normalize**. Each Sound pin has its own. Compile
  refuses a pin without one: the samples themselves are not read from a pin.
- Each row has a length of its own. A batch is filled up to its longest row, and
  the layers behind the pin read the lengths.
- **Apply** on the Data Input reads the files, and a run reads the ones that
  nobody has read yet before its first batch. Until then Compile says that the
  lengths of the sounds are not known.
- A file that many rows name is prepared once. Its features are made when the run
  starts, and kept in the project's `cache/audio`.
- All files are read at one sample rate: the one set for the column on the Data
  Input, or the one that most of them have.
- A **Number list** can count something in the sound of its row, such as how long
  each character of a text lasts. The Data Input says what it counts
  (**Counted in**); the numbers then become frames of the feature node.
- An empty cell is a missing value. A file that is not there, or is damaged, leaves
  its rows out of their part: the Console gives the number and the first name.

A graph with a Sound pin trains on this computer. See
[Speech data](../user-guide/training/speech-data.md) for a model that speaks.

### See a batch

The rows come from the code a run reads them with, in the order of its first
epoch, and with the settings on the screen, also before **Apply**. The graph
has to compile and its data has to be loaded; the tab says which of the two is
missing. It works in Data Pipeline mode too, for a graph with a model and a
loss. The first look can take as long as preparing the data for a run.

- The first 8 rows of the batch are shown, a column for each pin, with the
  pin's shape. A text is shown as text, a picture as a picture, and a sound can
  be played.
- **Previous** and **Next** go through the batches of the epoch.
- Rows with a length of their own are filled up to the longest one of their
  batch. The striped part of a sound is that filler. *Filler in this batch* and
  *Filler over the whole set* say how much of the work goes into it.
- **Lengths as they come** and **Similar lengths together** compare the two
  orders here. The setting itself is on the Batches tab.

### Stop after, and Find the largest that fits

**Stop after** ends a run after a number of optimizer steps or minutes of
training, when that comes before the last epoch.

**Find the largest that fits** tries batch sizes on the training device and
puts the largest one that fits into **Batch size**. It is off, with the reason,
when it cannot be tried.

### Gradient accumulation and reports

With gradient accumulation set to N, the optimizer takes a step after every
N batches, and once more at the end of each epoch for the batches left over,
so an epoch's gradients never reach the next epoch's first step.

**Report every** (Advanced) is how many batches pass between the training
loss and metrics the dashboard and the log show; 0 reports the first and the
last batch of each epoch only. Between reports the loss, accuracy, MAE and
RMSE are summed on the device, so training does not wait for them batch by
batch; validation and the final test read their sums once, at the end of the
pass. A loss that becomes NaN or infinite stops the run at the next report
(or the epoch's end), and the error names the batches since the report
before it; with **Report every** set to 1 it names the batch. The run's trace
(the Studio Debugger's training events) keeps a full event for each stage of
a report batch; every other batch adds only its stage times to the totals.
The **Health** gradient sizes are taken at the same points.

**Prefetch** (Batches) is how many batches are made ahead of the one being
trained on, on a thread of their own; 0 makes each batch when the model asks for
it. It acts on all data but rows with an answer for each token (a language model,
token tags), whose batches are always made when asked for. They wait in the
training device's memory, and the Compile report's estimate counts them.
**Worker threads** (Advanced) depends on the data:

| Data | Worker threads |
| --- | --- |
| Tables | How many threads share the columns of each batch, while they are converted; a table held on the device has nothing left to convert |
| Images and audio, also as the files of a **Picture** or **Sound** pin | How many threads decode the files when they are prepared, once; 0 takes every CPU core |

Neither changes which rows a batch holds, nor their order.

### Which rows make a batch

These settings choose the Train rows. Validation and Test keep all of their rows,
each once, in order; only **Batch size to validate** changes their batches.

| Setting | What a run does |
| --- | --- |
| **Rows to use** | *A share* keeps that part of the Train rows, the same part of each class. *One batch* keeps the rows of one batch. The seed chooses them once, so every epoch reads the same ones |
| **Batches an epoch** | An epoch ends after so many batches. When the rows run out first, they start again in a new order |
| **Rows per class** | Every batch holds so many rows of each of several classes |
| **Views of a row** | A row stands in its batch so many times, each copy with random changes of its own |
| **Weight column** | A row is drawn as often as its number says: 2 twice as often as 1, 0 never. An epoch keeps its length. The column is not an input of the model |
| **Similar lengths together** | Rows of about one length share a batch, so less of it is filler |
| **Count by: Length** | A batch holds as many rows as fit **Length of a batch**, filler included, and never more than **Batch size**. With several pins a row is as long as the longest of them |

Not every kind of data can follow each one. *Refused* means that the run stops
before it trains and says what to change:

| Setting | Table in memory | Table on disk (Parquet) | Sparse features | Token sequences |
| --- | --- | --- | --- | --- |
| **Rows to use**, **Batches an epoch**, **Views of a row**, **Batch size to validate** | Yes | Yes | Yes | Yes |
| **Rows per class** | Yes | Refused | Yes | Refused: a sequence has no class |
| **Weight column** | Yes | Yes | Refused: there is no column of numbers | In memory; refused for windows read from disk |
| **Similar lengths together** | No effect: every row has one size, with columns of padded tokens too | No effect | No effect | Yes; from disk, among the rows read together |
| **Count by: Length** | No effect: every row has one size. Refused for columns of padded tokens | As in memory | No effect | In memory, in tokens; refused for windows read from disk |

A table on disk is read a part at a time, within the data budget. **Rows per
class**, and **Count by: Length** for token windows, would need all of its rows at
hand. Raise the data budget so that the table is read into memory, and they work.
A windowed time series is a table of numbers; its rows have no classes.

A Weight column with a negative value or an empty one in a row the run uses is
refused, with the row's number. *One batch* leaves out the rows without a weight
above 0.

### What Compile checks

Compile holds the Data Loader's settings against the data and the graph, and
says on the node what to change:

| Setting | An error stops the run | Said, and the run trains |
| --- | --- | --- |
| **Weight column** | The table has no such column, or it is not a number column | A step before the Data Split still has to make it |
| **Rows per class** | The rows have no classes (a regression, a series, sounds as targets) | |
| **Balance training classes** | | The rows have no classes: it does nothing |
| **Views of a row** above 1 | Nothing in the graph changes a row at random, so the copies would be equal | Only a Dropout in the model makes them different |
| **Count by: Length** | | Every row has the same size: it changes nothing |
| **Rows to use** | | The run is a try: [its scores are not the model's](training-dashboard.md#a-run-on-part-of-the-rows) |
| **Stop after minutes** | | The optimizer has a learning rate schedule, which cannot end with the minutes |

Two settings that cannot both hold, and a value that is not one, are refused by
name.

Compile reads the data of the wired pins too, and stops with the reason, on the
node where the fix is, when:

| Of a wired pin | What to do |
| --- | --- |
| Its column is gone, or it has none | Choose another column, or **Match to the data again** |
| Its type cannot read a cell, or nothing here reads the type: a plugin is missing | Choose another type |
| It gives pictures, and no Resize sets their size | Put a **Resize** after the pin |
| A step for pictures is behind a pin that gives none | Take the step off that pin, or set the pin's type to **Picture** |
| A Dense gets its pictures as they are, height x width x channels | Put a **Flatten** or a global pool before it |
| A merge joins numbers to pictures | Make a row of the pictures first, with a **Flatten** or a global pool |
| Its rows have lengths of their own and go into a layer that needs one size | End the steps with a recurrent layer or a pool, or set **shorter rows** to the longest of the set |
| An Embedding has fewer rows than the pin has values or characters | Set the number the message names |
| It is the answer of a loss that learns something else: classes from numbers, or numbers from classes | Change the pin's type, or the loss |
| It gives recordings or their durations, and **cut after** has a number | Set it to *never*: recordings are read whole |
| A loss compares two pins step by step, and a row has more steps in one than in the other | Correct the data |
| It is the answer, the model is given the same pin, and its rows have a length of their own or it is the label | Take one of the wires off. Numbers, pictures and lists of one length may be [their own answer](../user-guide/training/learn-the-input-itself.md) |
| It is the answer, and another pin gives the model one of its columns, which is not one of pictures | Take the column out of that pin. Two Numbers pins that name exactly the same columns are fine |
| It is the answer of a Cross Entropy Loss whose **class_weight** is *balanced*, and not the label | Set the weight to *none* or *manual*, or make its column the label: the weights count the label's classes |

A graph with more pins than Data and Labels reads its table in memory, and takes
its Validation and Test rows from the Data Split. Cross-validation, group
training and the pair and triplet builders read Data and Labels only.

## Related

- [Node dialogs](node-dialogs.md)
- [Checkpoints, early stopping and resume](../user-guide/training/checkpoints-and-early-stopping.md)
- [Losses, optimizers and class imbalance](../user-guide/training/losses-and-optimizers.md)
