kind: changed
area: graph-editor
page: user-guide/graph-editor/compile-and-run.md

The compile report's memory estimate now gives the peak of a training step: it counts what the optimizer step and the backward pass add for a moment, gradient accumulation, the L1/L2 penalty, the gradients of frozen layers and what recurrent, attention and Transformer layers hold while they run (on an NVIDIA card a convolution over large images holds far less than was counted before), and it names what it cannot count. The estimate no longer builds the whole model, so a model larger than the device can be estimated without filling it.
