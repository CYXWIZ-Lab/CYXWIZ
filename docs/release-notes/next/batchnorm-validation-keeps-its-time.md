kind: fixed
area: training
page: reference/nodes/normalization/batchnorm.md

A graph with a **BatchNorm** no longer slows down epoch after epoch: its running mean and variance are kept as values after every training batch, not as a calculation over all the batches so far that each validation pass ran again. With the call-centre sentiment example on the CPU, validation passes took 25 s, 56 s, 136 s and longer, up to about 9 minutes. The same layers on test data took 81 s to 382 s per validation pass before the fix and under half a second each after it, with the same losses. The fix may also end the stop of such a graph on NVIDIA OpenCL ("Kernel parameter size larger than 4352 bytes"); that is not yet confirmed (see Known issues).
