---
title: Test a trained model
description: Run the trained model on the test part of the data, test a saved checkpoint, and find the results.
type: how-to
area: evaluation
audience: user
status: stable
since: 1.0.7
owner: evaluation
last_reviewed: 2027-01-02
related:
  - test-results.md
  - threshold-and-calibration.md
  - cross-validation-and-learning-curves.md
  - ../training/checkpoints-and-early-stopping.md
redirect_from:
  - ../../usage/testing.md
---

After training, test the model on rows it never trained on: the test part
of the graph's Data Split. The test runs from the **Train > Test** menu, and
its results open in Data Studio's **Results > Test**.

## Before you start

- The graph has a Data Split with a test part (or a dataset wired to its
  **Test** input; see [Split images and audio](../data-studio/split-images-and-audio.md)).
- The model is trained in this session, or you have a saved checkpoint of
  the graph.

## Run a test

1. Choose **Train > Test > Run Test** (**F8**). The whole test part runs.
   Optional: **Train > Test > Run Quick Test** runs only the first 10
   batches. Its results are marked *quick test* and are never taken for a
   full run.
2. The test runs in the background; **Background Tasks** shows it. When it
   ends, Data Studio opens **Results > Test** on it.
3. To open the results again later, choose **Train > Test > View Test
   Results**.

What the results show, section by section, is in
[Read test results](test-results.md).

## Which rows are tested

The test part is the one the model trained without. The Data Split the
model trained with (its ratios, **Stratified**, seed, the column whose rows
stay together, and the images a Quality node left out) is kept with the model
and in every checkpoint it
saves. When the graph's Data Split changed since, the log says so and the
test still reads the part the model never saw. Recordings with a labels file
are the exception: their **Group column** is refused when it is another one than
the model trained with. A checkpoint from an older
Engine that has no split recorded is tested with the graph's current split.

Image and audio graphs test their Data Split's test part through the same
image steps as training. Each image's file is kept with its result. An
audio dataset wired to the Test input must have the training dataset's
classes, in the same order: Run Test refuses one with other classes and
names it, as training does.

Run Test reads its data the way Train does: from the dataset the model
trained on (its prepared table when steps before the Data Split made one),
through the same batchers, for every kind of data Train reads (tables in
memory or on disk, sparse features, images, audio, token windows). A dataset
that was registered without a Data Input is refused by name, as Train
refuses it: load its file through a Data Input and Apply it.

Its loss, accuracy, MAE and RMSE are worked out as the run's own validation
and test figures are: the loss weighs each batch by its rows (a short last
batch counts for its rows, not as a whole batch), so Run Test on the rows the
run left out shows the test loss and accuracy the Training Dashboard showed
for them.

When you resume a pass, the Engine preserves the saved loss weight even
when the device cannot represent that count exactly in Float32.

For regression with scaled targets, Run Test applies each target's scale
to its prediction errors before computing MAE and RMSE. Each target value
counts once, including those in a short final batch.

A graph with branches (Split, Add, Concatenate) is tested like any other:
the model it trained in this session is the one tested.

A graph on the Data Loader's pins of a table of recordings and their texts reads the Data Split's
Test rows with the vocabulary and speakers' numbers the model trained with, and
reports the test loss and accuracy. It keeps no per-row results, so the
Results view has no predictions or confusion matrix for it: *Per-row
results are not kept for a graph that reads several inputs: the loss and
accuracy cover every row.* See
[Load recordings with their text](../training/speech-data.md#train-and-test).
A model trained with a
[Matching Pairs Loss](../training/losses-and-optimizers.md#matching-pairs)
has the test loss and its [recalls](../training/recall-of-matching-pairs.md) in
place of an accuracy.

## The trained run's classes and weights

A model trained in this session is tested with what its run worked out from
its Train rows: which class each label value is (texts, or numbers such as
1, 2, 3, numbered from 0), the class names, and a Cross Entropy loss's class
weights (`class_weight = balanced`). Run Test on a balanced graph therefore
shows the test loss the Training Dashboard showed for the same rows. Manual
class weights are read from the loss settings the model trained with.

A Test dataset on the Data Split's Test input, and the rows each
cross-validation fold scores, are read with the model's classes: a Test
table that holds only the classes `2` and `3` of a run trained on `1`, `2`
and `3` is read as the run's second and third class, not numbered again
from 0.

Run Test refuses a graph that changed since the model trained in a way that
changes what the test scores: the loss or its settings (the class weight
mode, for example), the output width (the last layer's units, the One-Hot
node's count), a batch mix (mixup, cutmix), the Normalize node's settings, the
Data Input's column roles or, for recordings, the feature node's settings (or
whether there is one: a model trained on the raw waveform reads no features)
and the recordings' sample rate or length, and the Data Loader's pins, or the pin
a loss learns. The message names the change, for example
*The graph changed since training (the loss is now NLL; the model trained
with CrossEntropy). Train again, or load the matching checkpoint.* It also
refuses when the training data's Train rows now give other classes than the
model trained on (*the training data changed since training*), naming both.

A table gives the model its number columns by their place, not by their names.
Run Test therefore refuses a table whose columns were renamed, moved, added or
removed since the model trained, a Test table of its own too, and names the
first that differs (*feature column 1 is 'height', but the model trained on 'age'*).
Where a pin that you added to the Data Loader lists its columns, it finds them by
name, and their order may change. A model trained in an older Engine kept no
names, and is tested without this check.

A checkpoint keeps the run's classes, their numbering and its class weights
(`preparation.json`, see [Checkpoints](../../reference/user-files.md#checkpoints)):
for a model loaded with **Load Checkpoint for Testing**, Run Test reads them
from it, as for a model trained in this session, and refuses a graph whose
targets, Normalize or excluded columns changed since (*The graph changed
since the checkpoint was trained (the Normalize node's settings changed).
Load a checkpoint of this graph, or train again.*). A checkpoint from an
older Engine (a `metadata.json` folder) keeps none: Run Test works them out
again from the training data's Train rows, as training did, and the log says
so. With the same data they are the run's own. A model of recordings is the
exception: a checkpoint that does not record the features it read is refused
(see [Train on audio](../training/audio.md#the-features-belong-to-the-model)).

## Test a saved checkpoint

1. Choose **Train > Test > Load Checkpoint for Testing...**. A folder picker
   opens in the project's `checkpoints` folder, listing each training run
   (`train-<id>`).
2. Pick a run (its best checkpoint is used) or a checkpoint folder: a best
   or a resume checkpoint, or a checkpoint from an older Engine, which opens
   read only (its weights, Data Split, tokenizer and kept decision). A
   checkpoint from an older Engine whose BatchNorm layers did not save their
   running statistics is refused with that reason: train the model again.
3. The Engine builds the graph's own model and loads the checkpoint into
   it. The graph on the canvas must compile with its Data Inputs applied;
   otherwise the load stops and lists what to fix.
4. Run the test as in [Run a test](#run-a-test).

Training with *save best checkpoint* keeps and restores its best epoch;
see [Checkpoints, early stopping and resume](../training/checkpoints-and-early-stopping.md).

## Save and compare results

- **Train > Test > Export Test Report...** saves the latest test as JSON
  (the same file as **Export JSON...** in Results > Test).
- **Train > Test > Compare Test Results...** opens Results > Test on
  **Comparison**: the latest test beside the one before.

## Keep or clear the latest test

Testing again replaces the latest test. To keep one:

1. In **Results > Test**, with the latest test showing, click **Keep as
   node...**. It is greyed, with the reason, until a test has run, a
   project is open and a graph is open.
2. The **Keep this test as a node** dialog opens. Type a **Name** (the
   graph's name and *test* to start with). The dialog shows how many test
   rows it saves and where: `results/tests/<name>_<date>_<time>.parquet` in
   the project.
3. Click **Keep**, or **Cancel**.

The Engine saves the rows as a snapshot (testing again does not change it),
and adds a **Data Input** reading that file and a **Test Evaluation** node
after it. A note under the view says what was kept; **Ctrl+Z** on the canvas
removes the two nodes, and the file stays. See
[Keep a test as a node](test-results.md#keep-a-test-as-a-node).

To forget the latest test, click **Clear** under the view. **Clear the
latest test?** asks first: *The latest test and the one before it are
cleared from Results.* Kept tests stay, and the `test_predictions` table
stays until the next test. Click **Clear** to confirm, or **Cancel**.

## How far one test can be trusted

One test split is one draw. **Train > Evaluate > Cross-validate** trains
the graph once per fold and scores each fold once; **Train > Evaluate >
Learning Curve** shows whether more rows would help. See
[Cross-validation and learning curves](cross-validation-and-learning-curves.md).

Changed in 1.0.8: the results moved from the Test Results window (and the
Confusion Matrix, ROC / AUC and PR Curve windows) into Data Studio's
**Results > Test**.

## If something goes wrong

**The test failed**: Results > Test shows the reason above the last
successful results; a failed run is never compared against. Background
Tasks shows the failed task, and `engine_log.txt` has the details.

**The loss is infinite or NaN**: a diverged model's loss is shown as it is,
with a warning in the **Console**; the test is not failed. A model whose
outputs themselves hold NaN or infinite values is refused with that reason,
as in training: no class can be read from them.

## Related

- [Read test results](test-results.md)
- [Choose a threshold and calibrate](threshold-and-calibration.md)
- [Feature importance](feature-importance.md)
- [Export a model](../deployment/export-a-model.md)
