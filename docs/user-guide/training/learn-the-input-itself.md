---
title: Train a model to give its own input back
description: Wire one pin of the Data Loader to the model and to the loss's Targets, train without a label, and sort rows by how badly the model gives them back.
type: how-to
area: training
audience: user
status: experimental
since: 1.0.8
owner: training
last_reviewed: 2027-01-01
related:
  - losses-and-optimizers.md
  - labels-and-targets.md
  - normalize-from-the-training-rows.md
  - ../../main-window/data-split-and-loader-dialogs.md
  - ../evaluation/test-results.md
---

A model can learn from rows that have no label: it learns to give each row back.
With a layer in the middle that is narrower than a row, it has to find what the
values of a row have to do with each other. Use it to

- **find odd rows**: a model of normal rows gives a row that does not fit back badly;
- **shorten rows**: the narrow layer holds a row in fewer numbers;
- **clean rows**: the model reads a row with noise and learns the clean one.

## Wire it

1. Wire the **Data** pin of the Data Loader to the first layer of the model, as always.
2. Wire the same pin to **Targets** of the loss. Leave **Labels** unwired.
3. End the model on as many values as a row has: a **Dense** with a unit for each
   number.
4. Make one layer in the middle narrower than that.

```
Data Loader --Data--> Normalize --+--> Dense 16 -> Tanh -> Dense 2 -> Dense 16 -> Tanh -> Dense 6 --Predictions--> MSE Loss
                                  |                                                                                  ^
                                  +-----------------------------------------------------------------------Targets----+
```

The pattern **Basic Autoencoder** has such layers ready: wire the **Data** pin to
its first layer and to the loss's **Targets**.

A pin with a name works the same way, such as a Numbers or a Picture pin beside
other pins. A graph may also learn a label beside its rows, with a second loss.

**The answer is what the model sees.** What **Normalize** and the steps behind the
pin make of a row is its answer, a random crop or flip too. It does not matter
whether the wire to **Targets** leaves the Data Loader or the Normalize. A step
that changes the rows must stand before both: when only one side has it, Compile
says where to wire the other.

## Pictures

End the model in one of two ways:

- on pictures of the same size: a **Conv2D** with as many filters as the picture
  has channels;
- on a **Flatten** and a **Dense** with height x width x channels units.

Compile says the size it needs when the last layer has another one. A folder of
pictures needs no classes for this.

## Choose a loss

| Values of a row | Loss |
| --- | --- |
| Any numbers | **MSE**, **L1**, **Smooth L1** or **Huber Loss** |
| All between 0 and 1, such as pixels or shares | the same, or **BCE Loss** after a **Sigmoid**, or **BCE with Logits** without one |

A loss that learns classes is refused, and so is a BCE after a Normalize or on a
column with values outside 0 to 1. Compile looks at part of a large table. The run
looks at every row before its first batch, and stops when one holds such a value.

Texts and sounds cannot be their own answer: their rows have a length of their own.
Lists of numbers can when every list has the same length and the loss is not a BCE.
Set **Shorter rows** of the pin to *filled up with 0, to the longest of the set*, so
that a Dense can read a list as one row.

## When Compile says that the model can copy

*"Every value has a way through"* means that no layer between the pin and the loss
is narrower than a row, and nothing disturbs the row on the way. The model can then
learn to copy its input, and a low error says nothing. The graph still trains. To
change it:

- give the model a layer with fewer values than a row. For pictures count height x
  width x channels of the layer's output. A skip around the narrow layer lets the
  row through as well;
- or put a **Dropout** before the first layer.

## Learn to clean rows

Give one column two pins: one with the disturbing step goes to the model, the other
goes to **Targets**.

```
seen  (picture) -> Resize -> Gaussian Noise -> Random Crop -> Horizontal Flip -> the model
clean (picture) -> Resize ------------------> Random Crop -> Horizontal Flip -> Targets
```

For numbers, give two **Numbers** pins the same columns, and put a **Dropout** or a
**Normalize** behind one of them. Both must name exactly the same columns. A pin
that holds only some of them gives part of the answer away, and Compile refuses it.

Two Picture pins crop and flip a row alike, also when one has more steps than the other.
With the noise on a single pin that goes to both, the noise would be part of the
answer, and the model would learn the noise too.

## Find the odd rows

1. Train on rows that are all normal: put those first in the table and turn
   **Shuffle** and **Stratified** of the Data Split off, or wire a table of their own
   to **Test** of the Data Split. It has the same columns, and needs no label.
2. Run **Test** and open **Results > Test > Errors**. The rows with the largest error
   come first, each beside what the model gave back: a picture with where it differs, or
   the columns that are furthest off. See
   [Errors of rows and pictures](../evaluation/test-results.md#errors-of-rows-and-pictures).
3. Type a limit in **Error above** and select **Save the *n* rows as a table** to work on
   the rows above it. The table `test_predictions` has every row: `row_id` is the row in
   the tested table, counted from 0, and `row_error` is its error.

A row's error is the root of its mean squared difference over its values, whichever
loss the model learns with. Rows of up to 128 numbers keep their true and predicted
values beside it, up to 20 million values for the whole test. Pictures, longer rows
and larger tests keep the error alone, and **Errors** reads them again when you look
at them.

There is no threshold that fits every set. Look at the errors of rows you know, and
check how often the top of the list is right before you rely on it.

The example `examples/cyxgraph/odd_readings/` finds a pump's odd readings this way,
and compares the result with luck and with a limit on each sensor.

## What does not work

- **Cross-validation** scores a column to predict, so it refuses such a graph. Use
  Train and the Data Split.
- **Accuracy** and the class views need classes. The run gives the loss, MAE and RMSE.
- **Save as Python** writes the training loop with the input as its target.
