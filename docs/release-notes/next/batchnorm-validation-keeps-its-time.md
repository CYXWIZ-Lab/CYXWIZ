kind: fixed
area: training
page: reference/nodes/normalization/batchnorm.md

A graph with a **BatchNorm** no longer slows down epoch after epoch: its running mean and variance are kept as values after every training batch, not as a calculation over all the batches so far that each validation pass ran again. With the call-centre sentiment example on the CPU, validation passes took 25 s, 56 s, 136 s and longer, up to about 9 minutes. The same layers on test data took 81 s to 382 s per validation pass before the fix and under half a second each after it, with the same losses. It also ends the stop of such a graph on NVIDIA OpenCL ("BatchNormModule::Forward failed on the ArrayFire device", "Kernel parameter size larger than 4352 bytes"): the call-centre example now trains on a GeForce GTX 1050 Ti over OpenCL to its early stop at epoch 32 of 82 batches each (it stopped at epoch 5 before), with every validation pass as fast as the first, and the known issue is removed.
