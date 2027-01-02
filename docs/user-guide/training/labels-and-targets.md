---
title: How training reads the label
description: Pick the label column, and see how training turns its values into classes or targets for each loss, and when it refuses them.
type: reference
area: training
audience: user
status: experimental
since: 1.0.7
owner: training
last_reviewed: 2026-12-31
related:
  - losses-and-optimizers.md
  - class-imbalance.md
  - ../../main-window/data-input-dialog.md
  - ../../concepts/padded-token-rows.md
  - learn-the-input-itself.md
redirect_from: []
---

The label is the column a graph with a loss learns to predict. You pick it on
the **Data Input** (on its **Columns** tab: select the column's type, then
**Label**), and training reads it the same way for a table in memory or on
disk, a sparse set, images and audio.

## The label column is the one you pick

A table has no label until you pick one: every numeric column is then an
input. A column named label, labels, class, target or y is offered above the
list (*'class' looks like the label*, **Use it**), but nothing takes a column
by its name for you:

- A graph with a loss that reads the label needs one. Without it the graph does
  not compile, and the error names the fix: pick a Label column on the Data
  Input, or on the Data Split (its Label column wins, for a label a step before
  it makes or renames).
- A graph whose losses all read the model's own input needs no label: see
  [Train a model to give its own input back](learn-the-input-itself.md). A
  column you pick as the label still stays out of the rows.
- A graph with no loss (clustering, statistics, a preview) needs no label.
- When the picked column is not in the table training reads (a step renamed
  or removed it, or another file was loaded under the same name), the run
  does not start and the message names the column and the table's columns.
  No other column stands in for it.
- A step that takes the label as its own **Label column** and builds a new
  table (Text Tokenizer, Count / TF-IDF Vectorizer, the projection steps)
  writes it out as `y`; training reads it there.
- A Validation or Test input without a label is read by the training
  input's label column.

## How a class label is read

When the loss reads classes from the label column (Cross Entropy, NLL, Focal,
a binary loss on a text label, pair and triplet class ids), training reads the
column once before the first batch and takes the classes from the **Train**
rows:

- **Whole numbers 0 to K-1** (K: the model's class outputs, the last
  layer's units or the One-Hot node's count) are the class numbers as they
  are.
- **Other whole numbers** (1 to 3, -1 and +1, codes such as 100 and 200)
  are numbered in number order: 1, 2, 3 become classes 0, 1, 2, and the
  numbers stay the class names.
- **Text** is numbered in sorted order (`delta`, `east`, `north`). Texts
  that are all whole numbers sort as numbers: `1`, `2`, `10`.
- Empty cells, NaN and empty texts are missing labels: training refuses
  them and names the column and the rows (fix: a Row Filter with
  `<label> IS NOT EMPTY`).

Training does not start, and the message names the column, the value and
its rows, when:

- a label is a fraction (`1.9`): a class label is a whole number or a text.
  To predict the number, use a regression loss (MSE, L1, Huber);
- the Train rows hold more different values than the model's K class
  outputs (often an id or a measurement picked as the label);
- the Validation or Test rows (of the split, or a supplied Validation or
  Test input) hold a class the Train rows do not have. With class numbers
  0 to K-1, every number below K is a class of the model: such a row is
  kept, and the run log warns that the model never learns that class from
  Train (it names the column, the part, the class and its rows).

A binary loss (BCE, BCE with Logits) reads a number label column as its
targets when every value is between 0 and 1 (0 / 1, or probabilities).
Exactly two other whole values (1 and 2, or -1 and +1) are its two classes,
numbered 0 and 1 in number order; two texts (no / yes) are numbered in sorted
order. Anything else (a third value, or a value outside 0..1 that is not one
of two whole values) stops the run, naming the column and the values.

A regression loss reads the label's values as they are, fractions included.
A graph with no loss, a forecast window and a language model's next tokens
read no class label.

## Labels against the outputs

Compiling the graph says the same earlier, on the **Data Input**, when it can
see what trains:

- a table loaded in memory, with no step before the **Data Split**: every row
  is read once (a fraction; more different values than outputs). A table read
  from disk (Parquet) and data that steps change first are checked when the
  run starts;
- an image folder: more classes than the class outputs (two for BCE) is
  refused;
- a regression loss (MSE, L1, Smooth L1, Huber) on one label column compares
  one value per row: its last layer needs one output.

More outputs than classes trains: an output no row has is never chosen.

## What the loss trains on

The loss decides the targets, the same for a table, a sparse set, images and
audio:

- Cross Entropy, NLL and Focal train on the class numbers, as PyTorch's
  losses take them, whether or not the graph has a One-Hot node (the
  One-Hot node only states the class count). With **mixup** or **cutmix**,
  Cross Entropy trains on the mixed class shares instead.
- A binary loss (BCE, BCE with logits) trains on the 0 or 1 of each row.
  Image and audio class folders (or a labels file's classes) must then be
  exactly two: other than two is refused when the run starts, for audio as
  for images, with the message the compile shows on an image Data Input.
- A regression loss (MSE, L1, Smooth L1, Huber) trains on the values. On
  images and audio it reads the numbers of the labels CSV: ages `7`, `21`
  and `35` are the targets 7, 21 and 35. Class folders named by numbers
  (`7/`, `21/`, `35/`) are read the same way, as those numbers. Folders
  named by words (`cat/`, `dog/`), or a CSV of names, with a regression
  loss do not start; the message names the loss and the data. The model
  then needs one output.
- Other losses (Dice, Tversky, Jaccard, a plugin loss on classes) train on
  one-hot rows.

**Padded tokens (token tagging, language models).** The sentences of a batch
are padded to one length. The padded tag positions, and a language model's
positions without a next token, hold one id that is no target: the loss's
**ignore_index** (Cross Entropy, NLL; `-100` by default, as in PyTorch). The
loss skips those positions, and the token accuracy and entity scores leave
them out. An **ignore_index** on the NER Sequence Builder or the Data Loader
gives way to the loss's when the loss sets one (the run log says so): a
builder at `-1` beside a loss at `-100` pads with `-100` and trains exactly as
`-100` on both. The builder's value is used when the loss sets none, and in
the builder's Data Studio preview table. Run Test of a language model does
not start when the graph's ignore_index changed since the model trained.

**A supplied Validation or Test input and a scaled target.** When a fitted
Standard Scaler scales the target on the Training branch, a Validation or
Test input on the Data Split's pins that the branch's steps do not transform
gets the same scaling on its targets (fitted on the Train rows), and the run
log warns, naming the input. Its other columns are read as they are.

## Related

- [Losses and optimizers](losses-and-optimizers.md)
- [Class imbalance](class-imbalance.md)
- [Data Input dialog](../../main-window/data-input-dialog.md)
- [Padded token rows in training](../../concepts/padded-token-rows.md)
