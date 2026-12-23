---
title: Tutorials
description: A six-lesson learning path from the main window to an exported model, then lessons on text, audio, time series, Python and more.
type: tutorial
area: general
audience: user
status: experimental
since: 1.0.8
owner: docs
last_reviewed: 2026-12-24
related:
  - ../install/index.md
  - ../main-window/start-page.md
  - ../user-guide/graph-editor/index.md
---

These lessons teach the CyxWiz Engine by doing. Each one runs start to
finish on a fresh install with a graph and a small dataset from the
`examples` folder, and each ends with links to the guides that go further.
Take them in order the first time.

## The learning path

1. [Tour the main window](tour-the-main-window.md) (10 minutes): create a
   project and learn where the canvas, the panels, the menus and the status
   bar are.
2. [Train your first model from a starter graph](first-model-from-a-starter.md)
   (15 minutes): open the **Multiclass image classification** starter, look
   at each node, compile it, train it and read the Training Dashboard.
3. [Bring in and prepare your own data](prepare-your-own-data.md)
   (20 minutes): load a table into Data Studio, profile it, fill and drop
   its missing values, and check it.
4. [Build a graph yourself](build-a-graph-yourself.md) (20 minutes): find,
   place and connect the nodes of a classifier, set their properties and
   compile it.
5. [Train, evaluate and understand the results](train-and-evaluate.md)
   (20 minutes): test a model on rows it never saw, read the confusion
   matrix and the classes, and see which inputs drove a prediction.
6. [Save, export and use a model](save-export-and-use.md) (15 minutes):
   save the graph, export the trained model, write it as PyTorch code, and
   test it again in a later session.

## Lessons by kind of data

Each of these opens another task starter of the start page and explains
what is particular to its data. Take lesson 2 first.

- [Classify text](text-classification.md): review sentences, a tokenizer
  and an embedding (**Text classification** starter).
- [Classify audio](audio-classification.md): spoken digits from their mel
  spectrogram (**Audio classification** starter).
- [Train a time-series forecaster](time-series-forecasting.md): monthly airline
  passengers, windows and a chronological split (**Time-series
  forecasting** starter).

## Python

- [Train a model from the Script Editor](python-in-the-script-editor.md):
  the digits network of lesson 2, written with `pycyxwiz` and run inside
  the Engine.

## Studio Debugger

1. [Debug a digit classifier with Studio Debugger](studio-debugger.md)
   (20 minutes). Capture one sample, compare epochs and replay layer calls.
2. [Watch tensors and pause training](studio-debugger-watches.md)
   (15 minutes). Scan recorded outputs, step through live calls and check
   runtime events and optimizer checkpoints.
3. [Find the first numerical difference between training runs](studio-debugger-differences.md)
   (10 minutes). Check alignment and inspect saved outputs and parameter gradients.
4. [Trace a gradient through two branches](studio-debugger-backward.md)
   (10 minutes). Follow the recorded execution order and inspect a branch sum.

## More lessons

These go further than the learning path. Take lessons 1 to 5 first.

- [Find customer segments with analysis nodes](analysis-demo-graph.md)
  (10 minutes): scale a customer table, project it with PCA, and compare
  K-Means and DBSCAN with the true segments on three plots.
- [Train a small ResNet image classifier from scratch](image-classifier-resnet.md):
  residual blocks, image steps once and per batch, label smoothing and a
  test score. Needs your own two-class image folder and, in practice, a GPU.
- [Compare two TF-IDF text classifiers](sentiment-text-classification.md):
  unigrams against unigrams and bigrams, stop words and negation, and a fair
  comparison. Needs your own labelled text CSV.
- [Train a looped language model with the Cyx Transformer Decoder](cyx-transformer-decoder-enwik8.md):
  a character-level model of Wikipedia text whose core is one decoder block
  run four times with one set of weights. Needs `enwik8.zip` (36 MB
  download); in practice needs a GPU.

## What the lessons use

| Lesson | Graph | Data in `examples/datasets` |
| --- | --- | --- |
| 1, 2, 5, 6 | **Multiclass image classification** (`examples/cyxgraph/mnist_mlp.cyxgraph`) | `digits_8x8.csv`: 1,797 handwritten digits, 8x8 pixels |
| 3, 4 | The graph you build; the finished version is `examples/cyxgraph/missing_values_fix.cyxgraph` | `patients_missing.csv`: 300 made-up rows with gaps |
| Text | **Text classification** (`review_sentiment_classifier.cyxgraph`) | `review_sentences.csv`: 3,000 review sentences |
| Audio | **Audio classification** (`speech_command_classifier.cyxgraph`) | `spoken_digits/`: 400 clips |
| Time series | **Time-series forecasting** (`timeseries/airline_passengers_dense.cyxgraph`) | `airline_passengers.csv`: 144 months |
| Python | `examples/python/digits_mlp.py` | `digits_8x8.csv` |
| Studio Debugger | `examples/cyxgraph/digits_sequence/DigitsSequence.cyxwiz` | `seq_digits.csv` beside the project, 320 handwritten digits |
| Customer segments | `analysis/customer_segments_analysis.cyxgraph` | `customer_segments.csv` beside the graph: 248 made-up customers |
| ResNet | `cats_dogs_resnet_scratch.cyxgraph` | Not shipped: a two-class image folder of your own |
| TF-IDF | The two TF-IDF graphs in `Sentiment analysis/` | Not shipped: a labelled text CSV of your own |
| Cyx Transformer Decoder | `cyx_transformer_enwik8/cyx_transformer_enwik8.cyxgraph` | Not shipped: `enwik8.zip`, downloaded into the folder's `data/` (read as it is) |

The samples are small so that every lesson trains in seconds to a few
minutes on a CPU. They are for learning the Engine, not for judging a
model. Where each one comes from, and its licence, is in
[the datasets README](../../examples/datasets/README.md).

More graphs to open and train, without a lesson, are listed in
[the examples README](../../examples/README.md): among them graphs that branch,
such as a text CNN with three kernels side by side.

## Get the examples

The Engine looks for the `examples` folder next to its program. When the
start page lists the five **Task starter graphs**, you have it.

If the start page says "No starter graphs found: the examples/cyxgraph
folder is not next to this Engine.", your package has no `examples` folder
(the 1.0.7 packages do not ship one):

1. Open the [CyxWiz repository on GitHub](https://github.com/CYXWIZ-Lab/CYXWIZ)
   and download it (**Code > Download ZIP**).
2. Copy the `examples` folder from the download into the Engine's install
   folder, next to the Engine program.
3. Start the Engine again. The starters appear on the start page.

## Before you start

- Install the Engine: [Install the Engine](../install/index.md).
- A GPU is not needed. Every lesson runs on the CPU; with a GPU pack the
  Engine uses the GPU. See [Add a GPU pack and verify it](../install/gpu-packs.md).
- Python is needed only for the Python lesson. See
  [First launch](../install/first-launch.md).
