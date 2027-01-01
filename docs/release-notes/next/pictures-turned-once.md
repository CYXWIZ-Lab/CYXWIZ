kind: changed
area: training
page: user-guide/training/train-and-watch.md

**A batch of pictures reaches the first convolution sooner on the CPU.** The layers over height and width hold a batch in another order than the files do, and each batch was turned four times to get there; now it is turned once. On a laptop's four cores a batch of 32 pictures of 224 x 224 took 360 ms and now takes 45 ms, one of 64 x 64 took 13 ms and now takes 3 ms. The results are the same, bit for bit.
