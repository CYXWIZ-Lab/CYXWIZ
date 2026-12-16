kind: added
area: training
page: user-guide/training/audio.md

A **Batch Norm** can now sit inside a Conv1D section (after the first Conv1D, before the Flatten or global pool that ends it), as `torch.nn.BatchNorm1d` on `[N, C, L]`: each channel is normalised over the batch's steps. When the batches carry each row's length (Whole clip audio, padded token rows), its mean and variance count each row's real steps only, the steps after them stay 0, and the running statistics keep torch's unbiased variance. Before, a Batch Norm there was refused by name. A batch with a single real step in all normalises to its shift (`beta`) with no gradient to its input instead of failing, as the Engine's Batch Norm already does elsewhere; PyTorch raises there. The PyTorch export writes it as `BatchNorm1d`, over the gathered real steps when the batches carry lengths, and Properties shows what it does there under **What it does**.
