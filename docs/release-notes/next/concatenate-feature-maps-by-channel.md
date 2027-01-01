kind: fixed
area: training
page: reference/nodes/merge-ops/concatenate.md

**Concatenate and Split join and cut feature maps along the axis you set.** Between convolutions, `dim` counts batch, height, width and channel, so 3 is the channels. Training took the number for another order: a Concatenate of two convolution branches with `dim` 3 stopped at the first batch, and with 1 it joined the widths. The U-Net pattern now joins its skip connections by channel, and the PyTorch script writes the same axis.
