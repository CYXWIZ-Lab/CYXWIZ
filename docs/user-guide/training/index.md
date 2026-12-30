---
title: Train models
description: Train a graph on this computer, watch and control the run, keep its best model, and tune, debug and extend training.
type: landing
area: training
audience: user
status: stable
since: 1.0.7
owner: training
last_reviewed: 2026-12-25
related:
  - train-and-watch.md
  - checkpoints-and-early-stopping.md
  - losses-and-optimizers.md
  - studio-debugger.md
  - ../../main-window/training-dashboard.md
---

Training turns a graph into a trained model. You set the run on the graph's
nodes (the Data Loader for epochs, batches and checkpoints; the loss and
optimizer for how the model learns), press **Train** (F5), and follow the
run in the Training Dashboard. The trained model then goes to testing and
export.

If prefetch stops because the worker could not activate the training device,
verify the selected device in **Preferences > Devices** and start a new run.
The worker checks the device before it reads a batch.

## The path to a trained model

```mermaid
flowchart LR
    A[Compile] --> B[Local Debug]
    B --> C[Train]
    C --> D[Watch the run]
    D -- stalls or overfits --> E[Adjust loss, optimizer, data]
    E --> C
    D -- done --> F[Test]
```

1. **Wire the loss and optimizer** and check that the graph compiles.
   [Losses and optimizers](losses-and-optimizers.md)
2. **Debug one sample** before a long run (F6).
   [The Studio Debugger](studio-debugger.md)
3. **Train and watch** (F5): the dashboard, pause, resume, stop.
   [Train a model and watch it](train-and-watch.md)
4. **Keep the best model** and stop when validation stalls.
   [Checkpoints, early stopping and resume](checkpoints-and-early-stopping.md)
5. **Test the model** on rows it never saw.
   [Evaluate models](../evaluation/index.md)

## Pages in this section

Run a training:

- [Train a model and watch it](train-and-watch.md): start, follow, pause,
  resume and stop a run, and read how it ended.
- [Checkpoints, early stopping and resume](checkpoints-and-early-stopping.md):
  the best checkpoint, early stopping, the checkpoint files, warm starts.
- [Training Dashboard](../../main-window/training-dashboard.md): every part
  of the panel.

Set up how the model learns:

- [Losses and optimizers](losses-and-optimizers.md): which loss for which
  task, the optimizers and their schedules.
- [How training reads the label](labels-and-targets.md): the label column,
  classes and targets for each loss.
- [Train on unbalanced classes](class-imbalance.md): class weights and
  balanced batches.
- [Normalize from the training rows](normalize-from-the-training-rows.md):
  a mean and std measured on the training part at each run, kept with the
  model.
- [Learning-rate schedulers](../../reference/nodes/categories/training.md#learning-rate-schedulers),
  [Gradient clipping](../../reference/nodes/categories/training.md#gradient-clipping) and
  [Regularization nodes](../../reference/nodes/categories/regularization.md).
- [How fine-tuning works](fine-tuning.md): what to start from, how much to
  train, memory and common problems.
- [Start from pretrained weights](start-from-pretrained-weights.md):
  PyTorch and safetensors weight files.
- [Import a published language model](import-a-published-language-model.md):
  one `.cyxmodel` from a downloaded model, to chat with or fine-tune.
- [Use a published model's tokenizer](use-a-published-tokenizer.md): the
  same token ids as the downloaded model.

Debug a model:

- [The Studio Debugger](studio-debugger.md): run Local Debug on one sample.
- [Layer capture](layer-capture.md): keep what every layer held during
  Local Debug and training.
- [Inspect layers](inspect-layers.md): the layer views of the Studio
  Debugger.

Search and special kinds of training:

- [Hyperparameter search](hyperparameter-search.md)
- [Neural architecture search](neural-architecture-search.md)
- [Load recordings with their text](speech-data.md): a table of recordings
  and the text spoken in each (paired speech), checked row by row, and
  trained and tested through its Data Loader's named pins.
- [Train a voice from real recordings](train-a-voice.md): a text to speech
  model of one person's voice, from recordings and their text alone.
- [Train on audio](audio.md): recordings in class folders or with a labels
  CSV.
- [Remove noise from recordings](remove-noise.md): a model that cleans
  recordings, trained from clean clips and a folder of noises.
- [Tell people apart by voice](tell-people-apart-by-voice.md): a voice
  embedding, whole people kept apart in the split, and the equal error rate.
- [Train a time-to-event model](time-to-event.md): a time column and an event
  column, the Cox Loss and the C-index, or boosted trees on the same loss.
- [Fit a classic Cox model](classic-cox-model.md): coefficients, hazard ratios
  and p-values of the Cox proportional hazards model, and each row's risk.
- [Combine predictions](combine-predictions.md): several models' risks or
  scores blended into one column, by rank average inside groups or by mean.
- [Metric learning](metric-learning.md): pairs, triplets and embeddings.
- [Fine-tune language models](fine-tune-language-models.md)
- [Generation previews](generation-previews.md): prompt a language model
  while it trains.

How it works:

- [What runs where on a GPU](../../concepts/gpu-providers.md)
- [Seeds and reproducibility](../../concepts/seeds-and-reproducibility.md)
