## Ending a convolution section

A CNN's feature map has to become one row per sample before
[Dense](../ml-layers/dense.md). Three nodes do that:

| Node | Row per sample | Dense after it takes | PyTorch |
| --- | --- | --- | --- |
| [Flatten](../shape-ops/flatten.md) | every value, `H x W x C` | `H x W x C` inputs | `torch.flatten(x, 1)` |
| [Global Avg Pool](../pooling/global-avg-pool.md) | each channel's mean over H and W, `C` | `C` inputs | `adaptive_avg_pool2d(x, 1).flatten(1)` |
| [Global Max Pool](../pooling/global-max-pool.md) | each channel's maximum over H and W, `C` | `C` inputs | `adaptive_max_pool2d(x, 1).flatten(1)` |

Global Avg Pool keeps the model small: after a `[16, 16, 32]` feature map,
Dense(2) needs 66 weights instead of Flatten's 16,386. Its gradient spreads
each channel's gradient evenly over the `H x W` positions; Global Max Pool
sends it to the position holding the maximum (the first one, as torch).
After a [Conv1D](../ml-layers/conv1d.md) the global pools work over the
sequence length instead.

## Attentive pooling

**Attentive Pool** ends a sequence as a global pool does, but the model learns
how much each step counts, for each channel on its own. It gives each channel's
weighted mean, then each channel's weighted spread (standard deviation), so
`[L, C]` becomes `2 x C` values. A small layer of **Attention size** units weighs
the steps; with **Know the whole clip** it also sees the row's plain mean and
spread. Padded steps get no weight. It is the usual end of a speaker recognition
model; see [Tell people apart by
voice](../../../user-guide/training/tell-people-apart-by-voice.md).

## Pooling along a sequence

[Max Pool 1D](../pooling/max-pool-1d.md) and
[Avg Pool 1D](../pooling/avg-pool-1d.md) run on `[L, C]`
samples, as `torch.nn.MaxPool1d` and `torch.nn.AvgPool1d`: `pool_size`,
`stride` (the pool size when not set) and `padding`, giving
`floor((L + 2 x padding - pool_size) / stride) + 1` steps. Max Pool 1D's
gradient goes to the first step holding the window's maximum; a NaN in the
window gives NaN, with the gradient at its last NaN, as torch. Avg Pool 1D divides by `pool_size`, the padding
counted (torch's `count_include_pad=True`). They run on a Conv1D's steps or any
other sequence, such as the data, an Embedding or a Transformer Encoder, and an
LSTM, an attention or any other layer that reads steps can follow them. A Dense
needs a Flatten or global pool first. With padded rows they read
each row's own steps only, as [Conv1D](../ml-layers/conv1d.md#padded-rows)
does.

Rules the compiler checks:

- A global pool needs a feature map: it follows a convolution, pooling or
  normalisation layer (or their activations). After Flatten or Dense there
  is no `[H, W, C]` sample to pool.
- No convolution layer comes after the Flatten or global pool.

See [Convolutional networks](ml-layers.md#convolutional-networks) for the
layers that run before it.
