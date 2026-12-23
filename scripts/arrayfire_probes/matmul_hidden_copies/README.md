# Hidden copies in ArrayFire's OpenCL matrix products

On some OpenCL drivers, `x * W` for a stack of layers holds one more copy of every
layer's weights at once when nothing waits between the products. The memory is
the program's, but `af::deviceMemInfo` does not count it.

Measured with ArrayFire 3.10.0, float32, 256 rows, layers of 4096 x 4096 (64 MB each).
Memory outside ArrayFire's count, the same in each of three rounds:

| GPU | Product | Idle | Peak, waiting after each layer | Peak, no waiting |
| --- | --- | --- | --- | --- |
| Intel Iris Xe | forward, 8 layers | 555 MB | 551 MB | 808 MB |
| Intel Iris Xe | forward, 16 layers | 556 MB | 552 MB | 1322 MB |
| Intel Iris Xe | input or weight gradient | 431 MB | 551 MB | 428 MB or less |
| Intel UHD 620 (older driver) | all | 130 MB | 132 MB | 132 MB |

The peak without waiting is 296 MB plus 64 MB a layer. ArrayFire's OpenCL backend
multiplies with CLBlast; that the copies are its temporary buffers, alive until
their work has run, is inferred, not proven. CUDA was not measured.

The Engine multiplies through `DeviceMatMul` (`cyxwiz-backend/src/algorithms/arrayfire_matmul.h`),
which on OpenCL waits once the queued products read 64 MiB. The third mode of the
probe uses it: on the Iris Xe the 16 layers then peak at 552 MB, no more than idle
(1322 MB without waiting), in each of three rounds.
