---
title: Losses and optimizers
description: Pick the loss and optimizer nodes for a model, wire them, and set their key values and learning-rate schedule.
type: how-to
area: training
audience: user
status: stable
since: 1.0.7
owner: training
last_reviewed: 2026-12-27
related:
  - train-and-watch.md
  - class-imbalance.md
  - checkpoints-and-early-stopping.md
  - ../../reference/nodes/categories/training.md
  - ../../reference/nodes/categories/regularization.md
---

Use this when you wire the end of a model: the loss that scores its output
and the optimizer that updates its weights. Both are nodes in the
**Training** group of the Nodes panel. A graph needs both to train; without them Compile reports "Graph must have a loss function
(MSELoss, CrossEntropyLoss, etc.)" or "Graph must have an optimizer (SGD,
Adam, AdamW, RMSprop, Adagrad, or NAdam)".

## Wire the loss and the optimizer

```text
Data Loader --Data--> layers ... --> Loss <--Labels-- Data Loader
                                      |
                                    Loss
                                      v
                                  Optimizer --State--> (optional) LR scheduler
```

1. Link the last layer's output to the loss's first input (**Logits**,
   **Predictions** or **Log Probabilities**, by loss).
2. Link the Data Loader's **Labels** output to the loss's second input
   (**Labels** or **Targets**).
3. Link the loss's **Loss** output to the optimizer's **Loss** input. A graph
   trains with one optimizer: Compile refuses a second one that a loss
   reaches.
4. Optional: put one regularization node between the loss and the
   optimizer ([Regularization nodes](../../reference/nodes/categories/regularization.md)), or a
   learning-rate scheduler on the optimizer's **State** output
   ([Learning-rate schedulers](../../reference/nodes/categories/training.md#learning-rate-schedulers)).

The batch size and the epochs are set on the Data Loader, not on the
optimizer; a batch size on the optimizer is ignored, and a warning says so
at training start.

## Pick a loss

| Task | Loss node | Model output it expects |
| --- | --- | --- |
| Classes (one label per row, image or clip) | **CrossEntropy / Token CE** | Raw scores (logits), one per class |
| Classes, a few rare ones matter most | **Focal Loss** | Logits |
| Classes, from log-probabilities | **NLL Loss** | Log-probabilities |
| Two classes or several yes/no labels | **BCE with Logits** | One logit per label |
| Same, from probabilities | **BCE Loss** | Probabilities in 0 to 1 |
| Numbers (regression) | **MSE Loss**; **L1 Loss** or **Smooth L1 Loss** / **Huber Loss** when outliers would dominate | One value per target |
| The model's own input, without a label | **MSE**, **L1**, **Smooth L1** or **Huber Loss**; **BCE Loss** or **BCE with Logits** when every value is between 0 and 1 | As many values as a row. See [Train a model to give its own input back](learn-the-input-itself.md) |
| Masks (segmentation) | **Soft Dice Loss**, **Tversky Loss**, **Jaccard / IoU Loss** | Probability masks, same shape as the targets |
| A label per token (tagging, language models) | **CrossEntropy / Token CE** | Token logits |
| Embeddings, pairs and triplets | **Contrastive Loss**, **Cosine Embedding Loss**, **Triplet Loss** | See [Metric learning](metric-learning.md) |
| Classes that are to be compared, not only named (people by their voice) | **Angular Margin Loss** | The output of a **Cosine Dense**. See [Tell people apart by voice](tell-people-apart-by-voice.md) |
| Time to event (a time and an event column; also called survival analysis) | **Cox Loss** | One log risk per row, no activation. See [Train a time-to-event model](time-to-event.md) |
| Two parts of a row that belong together, such as recordings and their texts | **Matching Pairs Loss** | The output of a **Paired Embeddings**, which ends the two encoders |
| Clean sound from noisy recordings | **SI-SDR Loss** with **Multi-Resolution STFT Loss** | Sound, from **Apply Mask**. See [Remove noise from recordings](remove-noise.md) |

CrossEntropy and Focal Loss apply the softmax themselves, and BCE with
Logits the sigmoid: a last **Softmax** (or Sigmoid) before them is left out
of the trained model (see [The loss and the last
activation](#the-loss-and-the-last-activation)), so you can keep one on the
canvas without harming the gradients. Prefer **BCE with Logits** over a
Sigmoid followed by **BCE Loss**: it is the numerically stable form. How the
label column becomes each loss's targets is in [How training reads the
label](labels-and-targets.md).

Most losses have **Reduction**: `mean` (default), `sum` or `none`. The
Preference Loss, the Cox Loss, the Angular Margin Loss, the Matching Pairs Loss
and the two losses on sound have none: the Cox Loss is the mean over its batch's
events, the Angular Margin Loss and the Matching Pairs Loss the mean over their
batch's rows, the SI-SDR and Multi-Resolution STFT Losses the mean over the
clips. The settings that matter most:

| Loss | Setting | Default | Effect |
| --- | --- | --- | --- |
| CrossEntropy | **Label Smoothing** | 0 | Trains on softened targets; 0.1 is common against overconfidence. |
| CrossEntropy, NLL | **Ignore Index** | -100 | Labels with this value (padding tokens) do not count. |
| CrossEntropy | **Class Weight**, **Class Weights** | none | Weights per class; see [Train on unbalanced classes](class-imbalance.md). |
| Focal Loss | `alpha`, `gamma` | 0.25, 2.0 | `gamma` lowers the weight of rows the model already classifies well; `alpha` scales the loss. |
| BCE with Logits | **Pos Weight** | 1.0 | Weight of the positive class. |
| BCE with Logits | **Label Smoothing** | 0 | Targets become `t x (1 - e) + e / 2`. |
| Smooth L1, Huber | `beta` | 1.0 | Where the loss changes from squared to linear. |
| MSE, L1, Smooth L1, Huber | **Targets** | as they are | log(1 + target) compares the predictions with the log of the targets; only for frames counted for each character. See [Padded targets](#padded-targets). |
| Tversky | `alpha`, `beta` | 0.5, 0.5 | Penalty of false positives and false negatives. |
| Angular Margin Loss | **Margin**, **Grow over (epochs)** | 0.2, 10 | The angle (radians) the right class has to win by, and the epoch it has grown to that value by, from 0 in the first. Validation always reads the whole margin. The scale is the Cosine Dense's. |
| Cox Loss | **Ties**, **Strata column** | Breslow, none | Breslow's approximation for tied times; the strata column scores the C-index inside each group (the loss is unchanged). |
| SI-SDR Loss | **Remove each clip's mean first** | off | For recordings with a constant offset. |
| Multi-Resolution STFT Loss | **Shape of the spectrum**, **Log magnitude** | 1, 1 | How much each of its two terms counts; 0 leaves one out. |
| Multi-Resolution STFT Loss | **Window (ms)**, **Hop (ms)** | 10 and 2, 25 and 5, 50 and 10 | The three resolutions, in milliseconds. |

## Matching pairs

The [Matching Pairs Loss](../../reference/nodes/training/matching-pairs-loss.md)
teaches two encoders which rows belong together: each row has to find its
partner among the rows of its batch. No answer is right or wrong on its own, so
such a run has no accuracy. It has its loss and its **mean recall**:

- The mean recall says how often a row finds its own item among the first 1, 5
  and 10 rows of the other side, over the whole Validation or Test part. The best
  checkpoint and early stopping follow the highest validation value. Read it
  beside the number of rows and what luck gives: see
  [Read the recall of matching pairs](recall-of-matching-pairs.md).
- The **Form** is set on the **Paired Embeddings** before the loss. **Sigmoid**, the
  default, asks of each pair on its own whether it matches. **Softmax** lets each
  row pick its partner among the rows of the batch, and gains more from large
  batches. On 5,024 recordings of a real voice, in batches of 32, Sigmoid found
  more partners in each of three runs
  (`examples/cyxgraph/matching_pairs/README.md`, "A real voice").
- In the Softmax form a model that guesses has a loss of ln(batch size), 2.08 for
  a batch of 8. The loss depends on the batch size in both forms, so compare the
  losses of runs with the same one.
- With **Drop last** on, the Train part needs at least one full batch; Compile
  refuses the graph otherwise.
- **Run Test** gives the recalls and the loss over the test rows and keeps no
  per-row results.
- Rows with the same text count as the same item in training, validation and
  Run Test.
- **Code** exports the graph for PyTorch only: see
  [Export the graph's code](speech-data.md#export-the-graphs-code).

## Padded targets

A **Sound** or a **Number list** pin of the Data Loader can be the target of
MSE, L1, Smooth L1 or Huber Loss. Its rows are padded after their own
frames or characters; these four losses read each row's length and count
its real steps only, as a masked mean in PyTorch. With **Reduction** mean,
the loss is the mean over the real values; with sum, their sum; none is
refused at Compile. The Training Dashboard's MAE and RMSE and **Run Test**
count the same values, and a resumed run keeps what an epoch counted before
the stop. Every other loss reads every position of its targets, the padding
too, and Compile refuses a padded target into it by name. How to wire a
durations model is in
[Train a durations model](speech-data.md#train-a-durations-model).

The clean clips of a [noise removal graph](remove-noise.md) are padded too.
The same four losses, the **SI-SDR Loss** and the **Multi-Resolution STFT
Loss** read each clip over its own samples.

## Several losses

A graph can train on several losses at once, such as two heads on a shared
trunk, each with its own loss. Link the **Loss** output of every loss to the
optimizer's **Loss** input, which takes any number of links.

- Each built-in loss has a **Weight** (default 1, a number above 0). The
  graph trains on the sum of each loss times its weight: one backward pass
  and one optimizer step a batch. Each loss keeps its own **Reduction**.
  A graph with one loss of another weight trains and reports that loss
  times its weight; the run's record and a saved model name it
  (`0.5 x MSE`).
- The training, validation and test loss is that total, and early stopping
  and the best checkpoint follow it. Accuracy, MAE and RMSE are those of
  the first loss, the loss node added first.
- **Run Test** shows the total and each loss with its weight.
- Once the graph compiles, each loss's Properties card shows its **Weight**
  and the **Prediction** it reads (the head and its shape a sample); a loss
  on one of several pins adds its **Reduction** and **Target**. One
  loss at weight 1 shows the card as before.
- The [Training Dashboard](../../main-window/training-dashboard.md#a-graph-with-several-losses)
  shows the total and each loss: a card each, the loss chart's lines
  (validation dashed), Statistics rows and metrics CSV columns. A resumed
  run draws each loss's earlier epochs.
- A loss that becomes NaN or infinite stops the run, and the message names
  that loss.
- Compile refuses, naming the losses: gradient accumulation above 1, an
  extension loss beside another loss, a metric-learning loss or a **Preference Loss** beside another,
  token tagging and language models, two losses on one prediction (allowed
  when both compare it with the clean clips of a [noise removal
  graph](remove-noise.md)), and two losses that read the labels in different
  ways.
- On [recordings with their texts](speech-data.md), a loss's **Targets** come from
  the Data Loader's pins, a **Monotonic Alignment** node's **Durations** or a
  **Duration Average**. Compile refuses targets made by another node of the
  model, such as a second encoder's output.
- The PyTorch code export writes every loss: a criterion for each, named
  after its target (`criterion_durations`, `criterion_speaker`; `head1`,
  `head2` ... when the losses share the labels), a `forward` that returns
  each loss's prediction in the losses' order (the order the loss nodes were
  added), and an example loop whose loss is each loss times its weight,
  summed, with every weight written (`0.1 * ... + 1 * ...`). A loss on
  log(1 + target) beside a loss on the same target as it is reads its own
  `durations_log`. The TensorFlow, Keras and PyCyxWiz exports write one
  loss and refuse such a graph by name.
- One loss of a weight other than 1: every export writes it (PyTorch
  `loss = 0.5 * criterion(...)`, TensorFlow and Keras
  `loss_weights=[0.5]`, PyCyxWiz `loss = 0.5 * loss_fn(...)`).
- Local Debug, Smoke Run and Explain run one loss: they refuse a graph with
  several and name its losses. It trains and tests in training and
  **Run Test**. On a graph with one loss, Local Debug and Smoke Run show
  and step that loss without its weight.

## The loss and the last activation

What a loss takes depends on the loss, and compiling the graph checks it
against the last operation before the loss (the last activation or layer,
looking through **Output**, **Identity**, **Dropout**, **Flatten**,
**Reshape**, **View**, **Squeeze** and **Unsqueeze**). The messages appear in
the compile report and on the node.

| Loss | Raw scores (a layer, Tanh, ReLU and the like) | Sigmoid, Hardsigmoid | Softmax | Softmax, then Tensor Log |
|---|---|---|---|---|
| Cross Entropy, Focal Loss | trains | warning: remove it | left out (info) | trains |
| BCE with Logits | trains | left out (info) | refused | refused |
| BCE Loss | refused: add a Sigmoid, or use BCE with Logits | trains | refused | refused |
| NLL Loss | refused: add Softmax then Tensor Log, or use Cross Entropy | refused | refused | trains |
| MSE, L1, Smooth L1, Huber | trains | trains | trains | trains |
| Soft Dice, Tversky, Jaccard | warning: add a Sigmoid | trains | trains | warning |
| Triplet, Contrastive, Cosine Embedding | no check | no check | no check | no check |
| Angular Margin Loss | a **Cosine Dense** trains; any other layer is refused | refused | refused | refused |

- **Left out** means the loss applies that activation itself: the node stays
  on the canvas, the trained model does not run it, and the compile report
  says so on the node. Only the last operation is left out; a Softmax inside
  the model (attention weights, a gate) is part of the model.
- A Softmax over one output is always 1, so the model cannot learn: compiling
  refuses it for every loss. Use a Sigmoid, or no activation.
- A layer from an extension or a Python node, a merge (Add, Concatenate) or a
  tensor operation as the last operation is not checked.
- Cross Entropy, Focal Loss and NLL Loss need at least two outputs, and the
  **Output** node's class count must equal the model's output width.
- Code export (PyTorch, TensorFlow, Keras, pycyxwiz) leaves out the same
  activation, so the exported script trains the model the Engine trains.
  TensorFlow and Keras write the cross-entropy with `from_logits=True` (raw
  scores in). The **Output** node is a marker: no export writes a layer for
  it.

## Unbalanced classes

When one class has far more rows than another, weight the loss
(**Class Weight** on CrossEntropy, **Pos Weight** on BCE with Logits, or
**Focal Loss**) or balance the Data Loader's batches. See
[Train on unbalanced classes](class-imbalance.md).

## Pick an optimizer

| Node | Default learning rate | Use it for |
| --- | --- | --- |
| **Adam** | 0.001 | A safe first choice for most models. |
| **AdamW** | 0.001 | Adam with decoupled weight decay (`weight_decay` 0.01); the usual choice for transformers. |
| **SGD** | 0.01 | Convolutional networks with a schedule; `momentum` 0.9, optional **Nesterov** and **Weight Decay**. |
| **RMSprop** | 0.001 | Recurrent networks. |
| **Adagrad** | 0.01 | Sparse features. |
| **NAdam** | 0.002 | Adam with Nesterov momentum. |

The settings shared by every optimizer, under **Schedule** in Properties:

| Setting | Default | Effect |
| --- | --- | --- |
| `lr_schedule` | `none` | The learning rate over the optimizer's updates: `none`, `warmup_cosine`, `warmup_linear`, `warmup_constant` or `one_cycle`. |
| `warmup_ratio` | 0.02 | The share of the updates spent warming up (with `one_cycle`, the share spent rising; 0.3 is usual). |
| `min_lr_ratio` | 0.1 | Where the decay ends, as a fraction of the learning rate. |
| `grad_clip_norm` | 0 (off) | Clips the gradients by their global norm before each update; see [Gradient clipping](../../reference/nodes/categories/training.md#gradient-clipping). |
| `weight_decay_exclude` | `none` | AdamW and SGD: parameters that skip weight decay (`norms_and_biases`; AdamW also `norms_biases_embeddings`). The learned scale and bias of a **Paired Embeddings** never decay, whatever it says. |

An optimizer's `lr_schedule` and a scheduler node both set the learning
rate, so Compile refuses the pair: set `lr_schedule` to `none` or remove the
scheduler.

To jump to the graph's optimizer, choose **Train > Optimizer Settings...**:
it selects the optimizer on the canvas and shows its settings in
Properties. A graph without one says "No optimizer in this graph".

To find a good learning rate or other values automatically, see
[Hyperparameter search](hyperparameter-search.md).

## Limits

- Training runs in 32-bit floating point (float32) on every device. Half,
  mixed and double precision are not available.
- One scheduler per optimizer and one regularization node per loss.
- Sample weights (a weight per row) are not supported; Compile warns that
  such settings are ignored.

## Changes

- Changed in 1.0.8: `lr_schedule` `one_cycle`.
- Added in 1.0.8: the **Cox Loss** for time-to-event targets.
- Added in 1.0.8: the **SI-SDR Loss** and the **Multi-Resolution STFT Loss**
  for models that take noise out of recordings.
- Added in 1.0.8: the **Angular Margin Loss** for embeddings learned from classes.
- Added in 1.0.8: the **Matching Pairs Loss** for two encoders that learn which
  rows belong together.

## Related

- [Train a model and watch it](train-and-watch.md)
- [Train on unbalanced classes](class-imbalance.md)
- [Train a time-to-event model](time-to-event.md)
- [Remove noise from recordings](remove-noise.md)
- [Read the recall of matching pairs](recall-of-matching-pairs.md)
- [Checkpoints, early stopping and resume](checkpoints-and-early-stopping.md)
- [Learning-rate schedulers](../../reference/nodes/categories/training.md#learning-rate-schedulers)
- [Regularization nodes](../../reference/nodes/categories/regularization.md)
- [Gradient clipping](../../reference/nodes/categories/training.md#gradient-clipping)
