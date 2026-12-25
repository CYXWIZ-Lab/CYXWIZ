---
title: Split images and audio
description: Split an image or audio dataset into train, validation and test with a Data Split, and see the parts before training.
type: how-to
area: data-studio
audience: user
status: experimental
since: 1.0.8
owner: data-studio
last_reviewed: 2026-12-25
related:
  - quality-analyzer.md
  - validate.md
  - ../evaluation/test-a-trained-model.md
  - ../training/tell-people-apart-by-voice.md
redirect_from:
  - ../../usage/image_split.md
---

A **Data Split** node splits an image or audio dataset into train,
validation and test, the same way it splits a table. The split is known
before training starts, so you can check that every class lands in every
part.

## Before you start

- An image or audio Data Input, loaded. An image dataset's index is built
  when the images load (see [Bring in data](bring-in-data.md)); the counts
  come from it.
- A **Data Split** node after the Data Input (and after a
  [Quality Analyzer](quality-analyzer.md), when you use one).

## Steps

1. On the canvas, select the **Data Split**.
2. In Properties (or the Data Split's dialog), set **Train ratio**, **Val
   ratio** and **Test ratio**.
   They should add up to 1; the compile warns when they do not.
3. Leave **Stratified** on (the default) to split each class on its own, so
   every part keeps the classes in the same shares as the whole set. Off,
   the whole set is shuffled once and cut. With a regression loss on the
   numbers of a labels CSV, each number is split on its own the same way.
   Optional: turn **Shuffle** off (on by default, the images are drawn into
   the parts by the seed). Off, they fill Train, then Validation, then Test
   in the dataset's order (each class on its own when stratified). It is the
   split's own setting, not the Data Loader's Shuffle.
4. Optional: change **Seed**. The same seed gives the same parts in every
   run, on every machine.
5. Compile (F7) and read the split in **Properties > As compiled** or in
   **Data Studio > ML readiness** (see [See the split before
   training](#see-the-split-before-training)).

The Data Split's seed is not the Data Loader's: changing the batch order
(the loader's seed) never moves an image from one part to another. A graph
without a Data Split uses 80 / 10 / 10 in one shuffle (seed 42), as tables
do.

The images split are the ones training reads: unreadable files and images
a Quality Analyzer leaves out are taken out first.

## What each part is for

- **Train**: the model learns from these. Only they are shuffled each epoch
  and only they get the random transforms (see
  [image transforms](../../reference/nodes/categories/preprocessing.md#image-transforms)).
- **Validation**: scored after every epoch, in the same order each time.
- **Test**: kept out of training and scored once at the end of training,
  and by **Train > Test > Run Test** (F8) and **Run Quick Test** (see
  [Test a trained model](../evaluation/test-a-trained-model.md)).

## Use another dataset for validation or test

Wire another loaded image Data Input into the Data Split's **Validation** or
**Test** input, and that dataset is the whole part. The training dataset
then splits into the parts that are left (with a wired Test, 80 / 10 / 10
becomes 90 / 10 / 0 of the training images). A wired dataset goes through
the same image steps (Resize, Normalize, ...) as the training images. Its
classes must be the training dataset's (same names, same order); otherwise
the compile refuses it, since the model's outputs would not line up.

## See the split before training

- **Properties > As compiled** on the Data Split: a table with a row per
  part (Train, Validation, Test) and a column per class (up to six classes;
  more show the totals only), a note for each wired dataset and for the
  images left out, and **Show the split in Data Studio**.
- The compile's messages: *Images: 20,000 train · 2,500 validation · 2,500
  test, by class (seed 42).* A class too small for a part's share gets a
  warning (*Class 'b' has 2 images: its validation part is empty*) with the
  fix: more images, or a larger ratio.
- **Data Studio > ML readiness**: a card per part (its share and each
  class's count, or *all of 'holdout'* for a wired dataset), a table of each
  class in each part with its share of that part, and a verdict. The parts
  count as balanced when every class's share in every part is within 2
  points of its share of the whole set; otherwise the first class that is
  off is named. The counts follow the Data Split's settings as you change
  them. More in [Check a dataset before training](validate.md).

## Keep whole classes apart

For a model that compares things it never saw (is this the same person, the
same product?), a test on the classes it learned says little. Set the Data
Split's **Parts are made of** to **Whole classes**: every class is then in one
part only, with all its rows. It works for audio, for images and for tables
with a class label, in memory and on disk.

1. Each part's number of rows is worked out from the ratios.
2. The classes are taken in an order drawn from the **Seed** (with **Shuffle**
   off, in the order they first appear), and each goes, with all its rows, to
   the part furthest below its number. So with few classes the parts' shares can
   differ from the ratios. **Stratified** has no say.
3. The model's outputs are the Train classes, numbered from 0. The others have no
   output, so Validation and Test have no loss and no accuracy: a **Pair
   Metrics** node over every pair of the part gives the equal error rate, which
   judges the run.

Properties and Compile show how many classes and rows each part got: "Whole
classes: 22 / 3 / 3 people and 1,320 / 180 / 180 recordings in Train / Validation
/ Test (seed 42)." When a step before the Data Split changes the rows of a table,
they are known only when the run starts.

Compile refuses, saying what to change: a part with fewer than two classes, a
part with one row of each class, datasets wired to the Validation or Test input,
a loss that does not read classes, mixup and cutmix, a group column whose values
hold rows of two classes, and a graph with no Pair Metrics over every pair. How to
build such a model: [Tell people apart by
voice](../training/tell-people-apart-by-voice.md).

## Audio

An audio dataset (a folder of class folders) splits the same way, with the
same three parts, the same settings and the same rule. Recordings that cannot
be used are taken out first (see [Train on
audio](../training/audio.md#see-what-was-left-out)). Its test part is
scored at the end of training as for images. A loaded audio Data Input
wired into the Data Split's Validation or Test input is that part whole,
with the same features. Training refuses it, saying why, when its classes
differ from the training dataset's (names and order) or its features have
another shape: load it with the same sample rate and length.

### Keep a speaker in one part

A labels CSV with a **Group column** on the Data Input (a speaker, a
recording session) splits by group instead: every recording of a value
lands in the same part, so the test part holds only voices the model never
heard. The rule, the same on every machine:

1. Each part's number of recordings is worked out from the ratios, as for a
   split that is not stratified.
2. The values are taken in an order drawn from the **Seed** (with **Shuffle**
   off, in the order of their first row). Reordering the CSV's rows moves no
   recording.
3. Each value goes, with all its recordings, to the part furthest below its
   number; ties go to Train, then Validation, then Test.
4. A part with a ratio above 0 that got no value takes the smallest value of
   the part that has the most (when it has two or more).

The split is then not by class, whatever **Stratified** says; the compile
says so. Whole groups cannot be cut finer, so with few of them the parts'
shares can differ from the ratios: four speakers at 0.8 / 0.1 / 0.1 give
50 / 25 / 25 %, and the compile warns when a part is more than 5 points off.
Fewer values than parts with a ratio above 0 is refused, naming the column.
How to set it up: [Train on audio](../training/audio.md#keep-each-speaker-in-one-part). When the
speaker is the class itself, no group column is needed: [keep whole classes
apart](#keep-whole-classes-apart).

## Related

- [Leave poor images out with the Quality Analyzer](quality-analyzer.md)
- [Check a dataset before training](validate.md)
- [Test a trained model](../evaluation/test-a-trained-model.md)
- [Explore your data](explore.md)
