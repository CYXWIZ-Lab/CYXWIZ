---
title: Seeds and reproducibility
description: Which seeds decide which random draws in a run, how exactly a seeded run repeats across platforms and devices, and how plugins keep it.
type: explanation
area: training
audience: user
status: stable
since: 1.0.7
owner: training
last_reviewed: 2026-12-31
related:
  - gpu-providers.md
  - ../user-guide/training/checkpoints-and-early-stopping.md
redirect_from:
  - ../usage/seeds_and_reproducibility.md
---

A seed makes a run repeat. With the same data, graph and seeds, the Engine
draws the same random numbers on Windows, Linux and macOS, and on the CPU,
CUDA and OpenCL devices.

## What a seed decides

| Seed | Where you set it | What it draws |
| --- | --- | --- |
| Data Split seed | Data Split node (42 in a graph without one) | Which rows go to Train, Validation and Test, when the split shuffles |
| DataLoader seed | DataLoader node (`seed`, `balance_seed`) | Which rows a run reads when it is told to use a share of them; batch order each epoch; under- and oversampling; the weighted sampler; image and audio augmentation |
| Model seed | DataLoader node (`model_seed`; -1 leaves it unset) | Weight initialisation, dropout masks and noise layers |
| Cross-validation seed | Data Studio, Results > Cross-validation | Fold membership (k-fold and stratified) and learning-curve subsets |
| Tool seeds | Explore tabs (Groups, Text), Tools > Utilities > Random, word embeddings, k-means, GMM, Random Forest, Gradient Boosting (when a row or column share is below 1), hyperparameter search, text generation | Each tool's own sample or start |

The split shuffles by its own setting, the Data Split's **Shuffle** (on by
default): on, the rows are drawn into the three parts by the Data Split seed;
off, they are cut in file order. The Data Loader's shuffle orders the batches
of each epoch by the DataLoader seed and never changes which rows are in a
part, so batch shuffling can be turned off to debug without the split moving.
A graph without a Data Split is split by the same rule at 80 / 10 / 10 with
seed 42, shuffled; it is not the last rows of the file. A time series is cut
in time order, whatever the setting.

Text sequences (token tagging and causal-LM windows) split by the same rule as
tables: the shares, the split's seed and its Shuffle decide each sequence's
part (a sentence or document id keeps its rows together), with or without a
Data Split. Causal-LM windows without a document column and without a Data
Split all train, with no validation part, since a cut could put one document
in two parts. **Stratified** does not apply to sequences (a sequence has no
one class), and a warning says so.

Each epoch reseeds the model draws from the model seed, and the batch order,
the class balancing (under- and oversampling, the weighted sampler) and image
and audio augmentation from the DataLoader seed, each with the epoch number,
so a run resumed from a checkpoint draws what the full run would have drawn,
for tables in memory and on disk, sparse features, images, audio and
sequences. Every training batch then reseeds the model draws from the model
seed, the epoch and the batch number: a batch's dropout masks and noise are
its own, whatever drew random numbers before it.

The DataLoader seed is 42 when you set none. A run without a model seed draws
one at its start and records it (in the run's trace, marked as drawn), so it
resumes exactly as a seeded run does: the resumed run continues with the seed
the first run drew. Set the model seed yourself to repeat a run from its
start.

## What a resumed run needs

A run continued from a resume checkpoint trains what the uninterrupted run
would have trained only on the plan it was saved with, so the resume compares
them first and refuses a difference by name, before anything is loaded:

- the graph, and the data files (each one's path, size and modification time:
  a file that grew or was rewritten is another file; a file a server node
  fetched for the job is compared by its content's SHA-256, since the node
  fetches it again when the job is sent again; a folder of recordings or
  images is compared by its files, so one added, removed or written again in
  its place is a difference; a checkpoint saved before the Engine recorded
  those files cannot continue a run on a folder);
- for recordings, their sample rate and length and the feature node's settings;
- the Data Split's parts (which rows are Train, Validation and Test);
- the batch size and gradient accumulation;
- the optimizer and its settings, the learning rate among them (the schedule's
  base rate when it has one);
- the loss and its settings (class weights, label smoothing ...);
- the epochs, when the optimizer's learning rate schedule (`one_cycle`,
  `warmup_cosine` ...) is laid over them: more epochs would change every
  later step's rate.

For example: "the batch size is 12; the checkpoint's run trained with 6".
More or fewer epochs at a constant rate continue, with a line in the log. So do
the Data Loader's **Stop after steps**, **Stop after minutes** and **Batch size
to validate**: they say how long a run trains and how it is judged, not what it
learns. Only **Stop after steps** under such a schedule is refused, as the
epochs are. A setting that chooses the rows of a batch (**Rows to use**, **Weight
column**, **Rows per class** ...) makes it a different graph once it is on; at its
default it is not counted, so a checkpoint saved before the setting existed
still resumes.

The resume is **exact** (the resumed run's steps are the uninterrupted run's)
when the run has its model seed, its data order replays, and it trains on the
same type of device. On another type (a CUDA run continued on the CPU) it
continues, but not exactly: each device adds float sums in its own order. The
run's record says why it is not exact. On the CPU an exact resume is the same
bit for bit; on one GPU its losses and weights agree with the uninterrupted
run's to about 1e-6.

## How close "the same" is

- **Exactly the same:** batch order, splits and folds, sampled rows, crop
  positions, flips and choices between options. These are whole numbers and
  uniform values, and they come out bit for bit the same on every platform
  and device.
- **The same to the last digits:** normal, gamma, Beta, binomial and Poisson
  values (noise, weight initialisation, MixUp, AugMix, the weighted
  sampler). These go through `log`, `exp` and `cos`, which each operating
  system and device may round differently in the last digit (about 1e-7 for
  float32 values on a GPU).
- **Training as a whole** repeats exactly on the same device and build on
  the CPU, CUDA and OpenCL. On ArrayFire's oneAPI backend it agrees closely,
  not exactly: some of its matrix products give different last bits from
  one run to the next. Across devices it starts from the same draws, but
  float sums on a GPU are added in a different order than on a CPU, so
  losses after many steps agree closely, not exactly.

## Why the draws are portable

The C++ standard library's shuffle and distributions give different numbers
with Visual Studio, GCC and Clang, and ArrayFire's normal draws
(`af::randn`) differ between the CPU and the GPU. The Engine therefore draws
through its own portable functions and makes normal values from ArrayFire's
Philox uniform draws, so a seed picks the same rows and numbers everywhere.

## For plugin and Python authors

- C++: draw through `cyxwiz/portable_random.h` (`cyxwiz::portable::Shuffle`,
  `Below`, `UniformInt`, `Uniform`, `Normal`, `Gamma`, `Beta`, `Binomial`,
  `Poisson`, `Discrete`) on a `std::mt19937` or `std::mt19937_64`.
  `std::shuffle` and the `std::*_distribution` classes give different
  numbers with each compiler.
- On ArrayFire, use a Philox engine (`AF_RANDOM_ENGINE_PHILOX_4X32_10`) and
  make normal values from its uniform draws. `af::randn` and the Threefry
  and Mersenne engines differ between CPU and GPU. The probe
  `scripts/arrayfire_probes/random_engine_portability` prints a device's
  draws to compare.
- The Engine's own source is checked by
  `scripts/checks/check_random_sources.py` (ctest `random_sources_check`).

## Changes

- Changed in 1.0.8: seeds repeat across operating systems and devices.
  Before, they repeated only on one operating system. As a result, the same
  seed gives different splits, batch orders, augmentation and initial
  weights than in 1.0.7, once; metrics of a rerun older project can move a
  little for that reason.

## Related

- [What runs where on a GPU](gpu-providers.md)
- [Checkpoints, early stopping and resume](../user-guide/training/checkpoints-and-early-stopping.md)
