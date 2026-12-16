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

Only Conv1D, [Max Pool 1D](../pooling/max-pool-1d.md),
[Avg Pool 1D](../pooling/avg-pool-1d.md), Batch Norm, activations and Dropout
run on the sequence, in one chain: a graph that branches (an Add,
Concatenate, Split, or Conv1D layers side by side) cannot hold a Conv1D in
this version, and Compile refuses it on the first Conv1D.
End it before Dense with **Flatten** (`C x L` values per sample, in torch's
`flatten` order), **Global Avg Pool** (each channel's mean over `L`, or mean
+ std) or **Global Max Pool** (its maximum: max-over-time pooling for text).
The compiler reports on the node a Conv1D or 1-D pool anywhere else (before
the first Conv1D, after Dense or after the Flatten), a Dense straight after
Conv1D, a Layer Norm inside the section, `groups` that do not
divide the channels or the filters, and a kernel (at its dilation) or pool
longer than the sequence.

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
