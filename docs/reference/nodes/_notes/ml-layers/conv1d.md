## Convolution over a sequence

Conv1D slides its kernel along one axis. It runs on `[L, C]` samples (a
length `L` with `C` channels), as `torch.nn.Conv1d(C, filters, kernel_size,
stride, padding, dilation, groups)` on `[N, C, L]`. The output is
`[floor((L + 2p - dilation x (kernel_size - 1) - 1) / stride) + 1, filters]`;
`same` padding (`dilation x (kernel_size - 1) / 2`) keeps `L` at stride 1
(odd kernels), `valid` adds none.

- **dilation** spreads the kernel's taps apart: kernel 3 at dilation 2 reads
  steps `t - 2`, `t` and `t + 2`. Stacked dilated layers see a wide context
  with few weights (a time-delay network).
- **groups** splits the channels: each filter reads `C / groups` of them.
  `groups` must divide both `C` and `filters`. `groups` equal to `C` is a
  depthwise convolution; follow it with a kernel-1 Conv1D (pointwise) for a
  depthwise-separable block. The weights are `[filters, C / groups,
  kernel_size]`, torch's own order.

A graph saved before these settings has `dilation` 1 and `groups` 1, and
computes as before.

It gets its sequence one of four ways:

- **As the first model layer on rows**, it reads each input row as channels
  laid end to end, torch's `x.view(N, C, L)`:

  | Data | Channels C | Length L |
  | --- | --- | --- |
  | Time Series Window (`input_width` W, `feature_cols`) | 1 + the feature columns | W |
  | Table rows of F numbers | 1 | F |

- **As the first model layer on audio features** (Spectrogram, Mel
  Spectrogram, MFCC), it convolves the `[frames, bins]` sample over the
  frames with one channel per bin, torch's `x.transpose(1, 2)`.

- **After an Embedding** (text), it convolves the `[L, E]` token vectors
  over the tokens with one channel per embedding dimension, torch's
  `x.transpose(1, 2)`. Activations and Dropout may sit between them.

- **After any other layer that gives steps**: a Transformer Encoder, an
  attention, an LSTM, GRU or RNN that returns its sequences, a Layer Norm, a
  Time Distributed or a Length Regulator. Each feature of a step is a channel.

```text
Text:   Data Input -> Embedding -> Conv1D -> ReLU -> Global Max Pool -> Dense -> Cross Entropy
Series: Data Input -> Time Series Window -> Conv1D -> ReLU -> Flatten -> Dense -> MSE
CNN-LSTM: Data Input -> Time Series Window -> Conv1D -> ReLU -> LSTM -> Dense -> MSE
```

## What can follow it

Any layer that reads steps can read a Conv1D's:
[Max Pool 1D](../pooling/max-pool-1d.md),
[Avg Pool 1D](../pooling/avg-pool-1d.md), Batch Norm, Layer Norm, activations,
Dropout, LSTM, GRU, RNN, the attention layers, a Transformer Encoder and Time
Distributed.

A Dense reads one row of values per sample. Before it, end the steps with
**Flatten** (`C x L` values per sample, in torch's
`flatten` order), **Global Avg Pool** (each channel's mean over `L`, or mean
+ std) or **Global Max Pool** (its maximum: max-over-time pooling for text).
For a Dense on every step, use
**Time Distributed**.

These need the Conv1D and pool layers before them to keep every step (padding
`same`, stride 1):

- a [Length Regulator](../ml-layers/length-regulator.md) and a Monotonic
  Alignment, which read one vector per character;
- a loss with one target per character, frame or token.

The compiler reports on the node a Dense straight after a Conv1D or a pool, a
Conv1D or 1-D pool after a layer that ended the sequence (a Dense, a Flatten, a
global pool), `groups` that do not
divide the channels or the filters, and a kernel (at its dilation) or pool
longer than the sequence. It warns in two cases:

- **The padding is read.** The batches carry each row's length, and a layer
  before the Conv1D (a Cross Attention) mixes the padding into the real steps.
- **The next tokens are read.** The targets are the next tokens, and the kernel
  reads tokens after each one: the model sees what it must predict. The Engine
  has no causal Conv1D; use a causal attention or a recurrent layer.

## In a graph that branches

Each branch has its own Conv1D layers, with their own kernels, strides and
padding, and reads the `[L, C]` steps that reach it: the data, an Embedding, or
any other layer that gives steps.

```text
Text CNN: Embedding -> Conv1D 3 -> ReLU -> Global Max Pool -+
          Embedding -> Conv1D 4 -> ReLU -> Global Max Pool -+-> Concatenate (dim 1) -> Dense
          Embedding -> Conv1D 5 -> ReLU -> Global Max Pool -+
Residual: Conv1D (same) -> ReLU -> Conv1D (same) -> Add (with the first ReLU) -> Global Avg Pool -> Dense
```

The text CNN is an example to run:
`examples/cyxgraph/branching/text_cnn_word_order.cyxgraph`. An even kernel, such
as 4, needs padding `valid`.

- **Add**, **Multiply**, **Average**, and **Concatenate** with `dim` 2 (the
  channels side by side) need branches that keep the same steps. When the rows
  carry their lengths, the branches must agree for every length, not only for
  the longest row. Compile refuses the merge otherwise and names both layers.
- **Flatten** gives the same row of values as in one chain. With padded token
  rows, the steps after a row's own are 0 in it.
- The PyTorch export writes such a graph. It refuses, by name, two branches that
  keep different steps of a padded row, a **PReLU** with more than one slope on
  the steps, and a graph with several inputs that are not the pins of
  recordings with their texts, or with word + part-of-speech fusion.

## Padded rows

When the batches carry each row's length (Whole clip audio, a Text
Tokenizer's padded token rows), every Conv1D and 1-D pool reads each row's
own steps only: the padding after a row is read as 0 (as `-inf` by Max Pool
1D), and the outputs past the row's own steps are 0. So the padding never
reaches a real output, and a row gives the same output in any batch. Each
layer knows its rows' steps from their lengths through the windows before
it, `floor((length + 2p - dilation x (kernel_size - 1) - 1) / stride) + 1`
(at least 0; a row with no step left gets none back from a later window's
padding), and the global pool that ends the section pools each row's own
steps. An LSTM, GRU, RNN, attention or Transformer Encoder after a Conv1D reads
each row's steps by the same formula. A row that a window leaves no step (a text
shorter than the kernel, with padding `valid`) gives 0 from an LSTM, GRU or RNN
and passes no gradient back. Without lengths every step is read, as before.

The PyTorch export writes the same: `masked_fill` before each window, the
lengths carried through each window with that formula, and the closing pool
over each row's own steps. In a graph that branches, and in a chain with a
Conv1D next to other layers on steps, each layer works out its rows' steps from
the rows' lengths by its own branch's windows (`steps_after`), and a row with no
step gives what it gives in the Engine: torch refuses to pack such a row for an
LSTM, and its attention gives NaN for one, so the code handles it apart. TensorFlow, Keras and PyCyxWiz refuse a graph
with Conv1D or a 1-D pool by name: export PyTorch, or train it in Studio.

A Conv1D graph on table rows and on an Embedding (with Global Avg Pool, and
the text CNN with Global Max Pool) is checked against torch: given torch's
parameters, the output and every parameter gradient match. So are Conv1D with
dilation and groups, the 1-D pools, and a section of both over padded rows
with masked steps, and models trained a few steps by the PyTorch export: chains,
branches, a Conv1D before and after recurrent and attention layers, with rows
shorter than the kernel, and a voice model.
Graphs that branch are checked over 20 training steps against torch running
each row alone: the text CNN above, residuals with stride 1 and 2, a Flatten
on two branches, and an LSTM beside a Conv1D. So are a Conv1D before an LSTM, a
Conv1D before a Transformer Encoder (both with rows shorter than the kernel) and
a Conv1D after one, and a voice model with Conv1D blocks around its text and
frame encoders, over 10 steps.
