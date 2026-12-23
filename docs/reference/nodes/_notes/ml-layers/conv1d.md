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

It gets its sequence one of three ways:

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

```text
Text:   Data Input -> Embedding -> Conv1D -> ReLU -> Global Max Pool -> Dense -> Cross Entropy
Series: Data Input -> Time Series Window -> Conv1D -> ReLU -> Flatten -> Dense -> MSE
```

In a graph of one chain, only Conv1D, [Max Pool 1D](../pooling/max-pool-1d.md),
[Avg Pool 1D](../pooling/avg-pool-1d.md), Batch Norm, activations and Dropout
run on the sequence.
End it before Dense with **Flatten** (`C x L` values per sample, in torch's
`flatten` order), **Global Avg Pool** (each channel's mean over `L`, or mean
+ std) or **Global Max Pool** (its maximum: max-over-time pooling for text).
The compiler reports on the node a Conv1D or 1-D pool anywhere else (before
the first Conv1D, after Dense or after the Flatten), a Dense straight after
Conv1D, a Layer Norm inside the section, `groups` that do not
divide the channels or the filters, and a kernel (at its dilation) or pool
longer than the sequence.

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

- **Add**, **Multiply**, **Average**, and **Concatenate** with `dim` 2 (the
  channels side by side) need branches that keep the same steps. When the rows
  carry their lengths, the branches must agree for every length, not only for
  the longest row. Compile refuses the merge otherwise and names both layers.
- **Flatten** gives the same row of values as in one chain. With padded token
  rows, the steps after a row's own are 0 in it.
- A Dense straight after a Conv1D is refused as in one chain. Time Distributed
  is a Dense on every step.
- An LSTM, GRU, RNN or attention layer that reads each row's own length needs
  the Conv1D and pool layers before it to keep every step: padding `same` and
  stride 1. With rows of one length any stride works.
- Code export does not write such a graph yet, and says so.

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
steps. Without lengths every step is read, as before.

The PyTorch export writes the same: `masked_fill` before each window, the
lengths carried through each window with that formula, and the closing pool
over each row's own steps. TensorFlow, Keras and PyCyxWiz refuse a graph
with Conv1D or a 1-D pool by name: export PyTorch, or train it in Studio.

A Conv1D graph on table rows and on an Embedding (with Global Avg Pool, and
the text CNN with Global Max Pool) is checked against torch: given torch's
parameters, the output and every parameter gradient match. So are Conv1D with
dilation and groups, the 1-D pools, and a section of both over padded rows
with masked steps, and two models trained a few steps by the PyTorch export.
Graphs that branch are checked over 20 training steps against torch running
each row alone: the text CNN above, residuals with stride 1 and 2, a Flatten
on two branches, and an LSTM beside a Conv1D.
