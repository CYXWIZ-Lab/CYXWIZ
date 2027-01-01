---
title: Train on unbalanced classes
description: Weight the loss per class or balance the training batches when some classes have far more rows than others.
type: how-to
area: training
audience: user
status: stable
since: 1.0.7
owner: training
last_reviewed: 2026-12-31
related:
  - losses-and-optimizers.md
  - train-and-watch.md
  - ../evaluation/test-results.md
---

Use this when one class has far more rows than another, so a model can
score well by mostly predicting the large class. The Engine offers two
remedies: weight the loss, or balance the batches the Data Loader draws.
Use one of them, not both.

To see how unbalanced your classes are, look at the label column in Data
Studio's [Profile](../data-studio/profile.md). To see whether the model
neglects a class, read the per-class figures of a test in
[Test results](../evaluation/test-results.md).

## Weight the loss

On a **CrossEntropy / Token CE** node, set **Class Weight**:

| Value | Does |
| --- | --- |
| `none` | Every row counts the same (default). |
| `balanced` | The Engine counts the classes in the Train part when training starts and weights each class by rows / (classes x rows of the class), as scikit-learn's `balanced` does. The log names the counts and the weights. |
| `manual` | Uses **Class Weights**: one number per class, in class order, separated by commas or spaces, for example `1, 4.5, 2`. |

With weights the loss is the weighted mean, `sum(w[y] x loss) / sum(w[y])`,
as PyTorch's `CrossEntropyLoss(weight=w)` computes it with class numbers as
targets, with or without a One-Hot node (with mixup or cutmix, which train on
class shares, it divides by the number of rows). Five Train rows of class 0
and one of class 1 give `balanced` weights `0.6` and `3`. `balanced` is the
same for every kind of data: a table in memory or on disk, a sparse set,
images and audio (their folder or CSV classes).

The Local Debug step and the Smoke Run use the run's weights, worked out from
the Train part of their data, so the debug step's loss on a balanced graph is
Train's first-batch loss, and the Studio Debugger's **Loss and Metric
Explainer** shows the weights the step used, each beside its class name
(`class weights: delta 0.825, east 0.825, ...`). Run Test uses the weights of
the run that trained the model, so its loss on a balanced graph is the test
loss the Training Dashboard showed (see [Test a trained
model](../evaluation/test-a-trained-model.md#the-trained-runs-classes-and-weights)).

Compile refuses `manual` without weights ("CrossEntropy class_weight=manual
requires class_weights."), a weight that is not a non-negative number, and a
list whose length differs from the number of classes. `balanced` stops the
run, with the reason, when a class has no rows in the Train part (its weight
would be infinite), and for data with no class labels to count (a forecast
window, a graph whose loss reads no label column): set the mode to `none`, or
give manual weights.

Class weights exist only on CrossEntropy. On another loss they are ignored,
and Compile warns. For two classes with **BCE with Logits**, use **Pos
Weight**; for rare classes in general, **Focal Loss**.

## Balance the batches

The Data Loader can draw the training batches so the classes come up
equally often:

1. Double-click the **Data Loader** and open its **Balance** tab.
2. Check **Balance training classes**.
3. Pick a **Mode**:
   - **Oversample minority**: repeats rows of the small classes up to the
     target;
   - **Undersample majority**: keeps only the target number of rows of each
     large class;
   - **Weighted sampler**: draws each row's class at random with equal
     chances, keeping the epoch's length.
4. Pick **Target per class**: `max`, `median`, `min` or a number.
   Optional: **Balance seed** fixes the draw.

Balancing changes the training batches only; validation and test keep
their real class mix, so their figures stay honest. It applies to tables (in
memory or read from Parquet on disk) with a class label, and to images and
audio by their class. When the Data Loader has pins of its own, the classes are
those of the label's pin if it is wired, or of the first wired pin that gives one
class for each row, such as a **Category** pin with the speaker. A **Category**
pin that is not wired is read when no wired one gives a class. A row that comes
twice in an epoch gets random changes of its own each time (an image flip, a
**Random** window, noise). Balancing does not apply to token sequences, nor to a
regression.

Two other settings of the Data Loader choose rows by class or by row, in place of
balancing: **Rows per class** (Batches) puts so many rows of each of several
classes into every batch, and a **Weight column** (Balance) says how often each
row is drawn. See
[Which rows make a batch](../../main-window/data-split-and-loader-dialogs.md#which-rows-make-a-batch).

When the data has no classes to balance, Compile says on the Data Loader that
**Balance training classes** does nothing. Rows with fewer than two classes are
read as they come, and the Console says so.

## Related

- [Losses and optimizers](losses-and-optimizers.md)
- [Train a model and watch it](train-and-watch.md)
- [Test results](../evaluation/test-results.md)
