## On a Conv1D's steps

In a model with Conv1D or 1-D pool layers, Batch Norm on a sequence's steps (a
Conv1D's, or those of a layer after or beside it, such as an LSTM that returns
its sequences) runs on `[L, C]` samples as `torch.nn.BatchNorm1d(C)` on
`[N, C, L]`: one mean and variance per channel, over the batch and every
step. Put it after each Conv1D, as raw-waveform networks such as M5 do (see
`examples/cyxgraph/audio/test_11_raw_waveform_m5.cyxgraph`).

When the batches carry each row's length (Whole clip audio, a Text
Tokenizer's padded rows), it reads each row's real steps only, after the
windows before it:

- the mean and variance count the batch's real steps, the padding left out,
  so a clip normalises the same in a batch of short clips as in a batch of
  long ones;
- the steps after a row's own stay 0, and get no gradient;
- the running estimates follow torch's rule over the real steps (the
  variance scaled by `R / (R - 1)` for `R` real steps); a batch with no real
  step leaves them as they are.

Evaluation and testing use the running estimates, so a clip then gives the
same output in any batch.

**One place it differs from PyTorch.** A training batch with a single real
step in all (one clip in the batch, one step left) has no variance to
measure. PyTorch raises an error there ("Expected more than 1 value per
channel when training"); the Engine, as its Batch Norm does everywhere,
gives the shift `beta` for that step, passes no gradient to its input, and
updates the running variance with factor 1. With `gamma` 1.5, `beta` 0.25,
momentum 0.1, the running mean 0 and variance 1, the step `x = 2` gives
`0.25`; the running mean becomes `0.2` and the running variance `0.9`. A
last batch of one short clip does not end the run. Keep the batch size at 2
or more for statistics worth learning from.

As the first layer of a chain, before a Conv1D that ends in a Flatten or a
global pool, a Batch Norm reads each sample as one row of
values: on audio it needs a Flatten before it (on the raw waveform it is
refused with `CW-C-0205`).
