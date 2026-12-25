---
title: Tell people apart by voice
description: Train a model that turns a recording into a voice embedding, and judge it by the equal error rate over people it never heard.
type: how-to
area: training
audience: user
status: experimental
since: 1.0.8
owner: training
last_reviewed: 2026-12-25
related:
  - audio.md
  - measure-and-export-embeddings.md
  - metric-learning.md
  - checkpoints-and-early-stopping.md
  - ../data-studio/split-images-and-audio.md
---

Use this to answer "are these two recordings of the same person?", also for
people who were not in the training data. The model learns to name the people
in Train; the layer before the names then gives each recording a short row of
numbers, its **embedding**. Two recordings of one person point the same way,
two people's point apart. **Tools > Compare Voices** then
[compares any two](#compare-two-voices).

The same graph works for any classes that are to be compared rather than
named: products in photos, machines by their vibration, rows of a table. On
screen the classes are then called classes, not people.

## Before you start

- Recordings with one folder per person, or a labels CSV with the person in
  its label column (see [Train on audio](audio.md)).
- Two recordings or more of each person, and enough people: a model that
  learned from fewer than about 100 knows those people, not people in general.
  Compile warns below 100.

## The graph

```text
Data Input -> Data Split (whole classes) -> Data Loader -> Mel Spectrogram -> Normalize
 -> Conv1D -> ReLU -> Squeeze-Excitation -> Conv1D -> ReLU
 -> Attentive Pool -> Dense (the embedding) -> Cosine Dense -> Angular Margin Loss -> Adam
                              |
                              +--> Pair Metrics (every pair, cosine)
Data Loader --Labels--> Angular Margin Loss, Pair Metrics
```

## Steps

1. On the **Data Split**, set **Parts are made of** to **Whole classes**. A
   person is then in one part only, with all their recordings, so Validation
   and Test hold people the model never heard. The line below the setting says
   how many: "28 people: 22 in Train, 3 in Validation, 3 in Test."
2. After the convolutions, add an **Attentive Pool**. It turns a clip of any
   length into one row: the mean and the spread of each channel over time,
   where the model learns which moments count. **Know the whole clip** lets
   each moment be weighed against the clip's own average.
3. Add a **Dense** for the embedding: 64 to 256 units, no activation after it.
4. Add a **Cosine Dense**. Leave **Classes** on **One for each Train class**:
   it counts the people in Train when the graph compiles, so nothing changes
   by hand when recordings are added. **Scale** 30 fits most sets.
5. Add an **Angular Margin Loss** and link the Data Loader's labels to its
   **Targets**. It takes the scale from the Cosine Dense. **Margin** 0.2 is the
   usual value for voices; it grows from 0 over the first epochs (**Grow over
   (epochs)**).
6. Add **Pair Metrics** beside the graph: its **Embeddings** from the embedding
   Dense (not from the Cosine Dense), its **Class IDs** from the Data Loader's
   labels. Keep **Pairs** on **Every pair of the part** and **Compare by** on
   **Cosine**.
7. Compile (F7). The messages give the parts: "Whole classes: 22 / 3 / 3
   people and 1,320 / 180 / 180 recordings in Train / Validation / Test (seed
   42)."
8. Click **Train**.

## The equal error rate

Every recording of the part is compared with every other. A threshold on the
cosine decides which pairs are taken for one person. Low, it takes two people
for one; high, it takes one person for two. The **equal error rate** is where
the two mistakes are equally frequent: 0 % is perfect, 50 % is chance.

It judges the run in place of the validation loss. The Validation and Test
people have no output in the model, so they have no loss and no accuracy. The
Training Dashboard draws the rate per epoch, the best checkpoint is the epoch
with the lowest one, and early stopping counts the epochs without a new lowest.
The Console says which epoch leads: `Best so far: epoch 21, val_eer=9.8 %`.

After training, and in **Train > Test > Run Test**, the Test people give:

- **Equal error rate**, with the number of people and pairs it is of.
- **Threshold**: the cosine at that point. Two recordings that score it or
  more are taken for one person.
- **Detection cost** at P 0.01, the figure speaker recognition papers report
  beside the rate: it weighs a false match much more than a miss.
- **Scores of the Test pairs**: how the pairs of the same person and those of
  different people are spread over the cosine. The less they overlap, the
  better the model.

The best checkpoint keeps the threshold and these scores (`pair_scores.json`):
[Compare Voices](#compare-two-voices) reads them. Few people give a coarse
rate: with 3 people in Test, one that sounds like another moves it a lot.

## Compare two voices

**Tools > Compare Voices** says whether two voices are the same person. It
reads the checkpoint folder alone, not the data or the graph on the canvas, and
any recording the Engine reads will do, of any sample rate.

1. Open the window. It loads the last model trained or loaded in this session,
   when that run kept a best checkpoint. For another model, choose **Change
   model...** (**Choose a model...** when none is loaded) and pick a run's
   folder, or one of its checkpoint folders. A model whose graph does not say
   which layer gives the voice is refused with the reason: it needs a **Pair
   Metrics** (step 6).
2. Under **Voice 1**, press **Add...** and choose one or more recordings of the
   person you know. Under **Voice 2**, press **Choose...** and pick the
   recording you ask about, or several of one person.
3. Press **Compare**. It answers **Same person** or **Different people**, with
   the score and the threshold, and marks the score among the pairs of the
   model's Test. Recordings that were heard once are not heard again, so the
   next comparison with them is there at once.

Each recording can be played. A recording in both voices is not taken: it
always fits itself. A silent recording, one the Engine cannot read, and one too
short for the model are refused by name.

**Threshold** starts at the value of the model's Test, where both mistakes are
equally frequent. Type a higher one to take fewer strangers for the same
person; more real matches are then missed. **How sure** says how often each
mistake happened among the Test pairs at the threshold you use. A model without
a Test has no threshold of its own: open its graph and run **Train > Test > Run
Test** with it, or type one.

How the score is made: each recording gives its embedding, brought to length 1;
a voice is the mean of its recordings' embeddings, so more recordings make it
steadier; the score is the cosine between the two. A model whose **Pair
Metrics** compares by **Distance** is compared by the distance between the two
means instead: there, lower is more alike.

A comparison is **not proof of who someone is**. The model can be wrong as
often as its equal error rate says, more often on recordings unlike the ones it
learned from, and it does not notice a voice that was played back or made by a
machine.

The window takes turns with training, Run Test, Explain, Feature Importance,
Language Model Generation, Speak and Clean a Recording. While one of them runs,
**Compare** is off and says why. Closing the window stops the job and frees the
model's memory.

## Use the embeddings

- **Embedding Output** on the same Dense writes a row of numbers per recording
  to a Parquet file; see [Measure and export
  embeddings](measure-and-export-embeddings.md).
- The local inference server's `/v1/embeddings` gives the numbers of the layer
  the side nodes read, not the scores of the Train people.
- The example `examples/cyxgraph/speaker_verification/` trains this graph on
  Mini LibriSpeech, 54 people reading aloud, which a script downloads.
- The PyTorch code export writes the whole graph, the pool, the Cosine Dense
  and the loss as classes of their own, with the number of people counted from
  the data.

Compare embeddings by their cosine. Their length says nothing.

## If something goes wrong

**nothing here would judge the run**: the parts are whole classes and no **Pair
Metrics** compares every pair. Add it (step 6), or set its **Pairs** to **Every
pair of the part**.

**a part needs two at least, to tell one from another**: Validation or Test
got one person. Give the part a larger share, or add more people.

**each person in Validation has one row only**: there is no pair of the same
person to compare. Add more recordings of each.

**needs a Cosine Dense before it**: the **Angular Margin Loss** is linked to
another layer. Put a **Cosine Dense** between them.

**they cannot be counted**: the data is not loaded, or a step before the Data
Split changes its rows. Load the data, or set **Classes** to **Typed** and type
the number of people in Train.

**classes typed, and Train has ... people**: set **Classes** back to **One for
each Train class**, or type the number the message gives.

**pools steps over time, [steps, channels], and gets ...**: the **Attentive
Pool** follows a layer that already gives one row. Put it after a **Conv1D** or a
recurrent layer that returns its sequences.

**keeps the rows of each '...' together, one of which has rows of two
classes**: the labels CSV has a **Group column** whose values hold several
people. Whole people are kept apart without it: pick no group column.

## Limits

- Up to 4,096 recordings of a part are compared (about 8 million pairs). Of a
  larger part that many are taken, spread evenly over it, and the Console says
  so.
- With whole classes, the Data Split makes Validation and Test itself: datasets
  wired to its other inputs are refused. So are cross-validation,
  hyperparameter search and training in a group.
- So the equal error rate is always of people in the same data set. To hear how
  the model does on others, compare them in **Tools > Compare Voices**.
- The TensorFlow, Keras and PyCyxWiz code exports do not write these layers and
  say so.

## Related

- [Train on audio](audio.md)
- [Split images and audio](../data-studio/split-images-and-audio.md#keep-whole-classes-apart)
- [Measure and export embeddings](measure-and-export-embeddings.md)
- [Train embeddings with pairs and triplets](metric-learning.md)
