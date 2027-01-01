---
title: Read the recall of matching pairs
description: How two encoders are judged by recall@1, 5 and 10 over a whole part, what luck gives, and which numbers can be compared.
type: explanation
area: training
audience: user
status: stable
since: 1.0.8
owner: training
last_reviewed: 2026-12-30
related:
  - losses-and-optimizers.md
  - speech-data.md
  - checkpoints-and-early-stopping.md
  - ../evaluation/test-results.md
---

A graph that ends two encoders in **Paired Embeddings** and a **Matching Pairs
Loss** learns which rows of two parts belong together, such as recordings and
their texts. No answer is right or wrong on its own, so the run has no accuracy.
It is judged by a search: given a text, how soon does its own recording come up?

## How the recall is counted

After each validation, and in the held-out test and **Run Test**, the Engine
takes every row of the part, not one batch. For each row of one side it puts all
rows of the other side in the order of their scores.

- **Recall@k** is the share of the rows that have their own item among the first
  k. It is counted for k = 1, 5 and 10, from the text to the audio and from the
  audio to the text. The names are those of the parts that reach the two sides.
- The **mean recall** is the mean of those six. The run is judged by it: the best
  checkpoint and early stopping follow the highest validation value.
- Rows with the same text are one item. Finding any of them counts.
- Rows with equal scores come in the order of the data. A model that gives every
  row the same numbers therefore gets what luck gives, never 100 %.

The training rows have no recall. The model changes at each of their steps, and
their part is larger, so the number would not compare with the validation one.

## Read it beside the number of rows and chance

Recall means little on its own, because luck finds more in a small part. Of 20
rows, 10 drawn blindly hold the right one half of the time: a recall@10 of 50 %
says that the model learned nothing.

| Rows, each an item of its own | Recall@1 by luck | Recall@5 by luck | Recall@10 by luck | Mean recall by luck |
| --- | --- | --- | --- | --- |
| 20 | 5 % | 25 % | 50 % | 26.7 % |
| 100 | 1 % | 5 % | 10 % | 5.3 % |
| 1,000 | 0.1 % | 0.5 % | 1 % | 0.5 % |

So each value comes with the number of rows it is over and the chance level of
that part. Items that repeat make luck better, and the chance shown counts them.

Compare two models only on the same rows. The same model has a lower recall on a
larger part.

A model can also beat luck by something easier than what it should learn. A longer
text takes longer to say, so its length alone finds some recordings. Count what
such a clue gives before you judge a recall: the README of the
[example](#try-it-on-an-example) does it for the length.

## Where it shows

The Console gives it for each epoch, then the epoch that leads:

```text
Epoch 12/30: loss=0.4120, val_loss=0.6350, val_mean_recall=72.1 % (160 rows, chance 3.3 %), text -> audio recall@1/5/10=52.5 % / 78.1 % / 88.1 %, audio -> text recall@1/5/10=50.0 % / 76.9 % / 86.9 % (3.1s, 900 samples/sec)
Best so far: epoch 12, val_mean_recall=72.1 %
```

- The [Training Dashboard](../../main-window/training-dashboard.md) has the card
  **Validation mean recall** and, under the cards, the table **Recall of the
  Validation rows**: the six recalls, with what luck gives in the row **Chance**.
  **Best epoch** and **Last epoch** switch the table between the two.
- Its chart **Mean recall (%)** has a dashed line at the chance level and a dot at
  the best epoch.
- **Results > Test** shows the mean recall, the same table for the Test rows, then
  the rows, the different items and the chance of the mean. The exported CSV and
  JSON hold the same figures.
- The [Studio Debugger](studio-debugger.md) gives the mean recall beside the loss
  of the Validation rows, the best saved epoch and the held-out test, also for the
  runs it saved. The training rows have the loss alone.

## The scale and the bias

**Paired Embeddings** learns one number beside its inputs, the **scale**: it says how
far apart the scores of a right and a wrong partner are. The Sigmoid form learns a
second, the **bias**, which it adds to every score.

- The Training Dashboard has a card for each: its value after the last epoch, or at
  the best epoch once the run has ended with that epoch's model, and where it
  started. The chip **Scale** in **Charts** adds a chart of the scale.
- **Results > Test** gives the values of the tested model, with the start values
  the node sets.

A scale that grows says that the model gets surer of its answers. It is held at
100.

## The recall and the validation loss

The loss compares each row with the other rows of its batch, so it grows with the
batch size: a model that guesses has a Softmax loss of ln(batch size). Losses of
two batch sizes do not compare. Recalls do: they are over the whole part whatever
the batch size.

A [hyperparameter search](hyperparameter-search.md) of such a graph therefore scores
its trials by the mean recall unless you choose the loss. By the loss, keep the
batch size the same in all trials.

## Limits

- A part of 10 rows or fewer always has a recall@10 of 100 %. Compile warns about
  it, and Run Test says it.
- One row, or rows that all have the same text, have no recall: there is nothing
  to find. The card then says "nothing to find", and such an epoch is never the
  best one.
- Of more than 32,768 rows only the first 32,768 are compared, and a line under the
  table says so.
- A row for which the model gives a NaN counts as not found.

## Try it on an example

`examples/cyxgraph/matching_pairs/` has two graphs that learn which made-up
recording says which text: `matching_pairs_softmax.cyxgraph` and
`matching_pairs_sigmoid.cyxgraph`, the same but for the form of the loss. The
recordings come with the Engine: open a graph, select **Train**, then **Run
Test**. Its `README.md` says what luck and length give there.

`examples/cyxgraph/pictures_and_texts/` does the same for pictures and their
captions: one table names a picture file and a caption in each row, and one Data
Loader gives both
([Pictures beside other columns](../../main-window/data-split-and-loader-dialogs.md#pictures-beside-other-columns)).

## Related

- [Matching pairs](losses-and-optimizers.md#matching-pairs): the loss and its two
  forms.
- [Load recordings with their text](speech-data.md)
- [Checkpoints, early stopping and resume](checkpoints-and-early-stopping.md)
- [Read test results](../evaluation/test-results.md)
