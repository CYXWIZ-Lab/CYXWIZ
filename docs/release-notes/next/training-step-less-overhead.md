kind: changed
area: training
page: user-guide/training/train-and-watch.md

A training step spends less time outside the network, on every device and for every model trained from a table. A step that updates the weights from one batch (no gradient accumulation) no longer weights each gradient by the batch's size and divides it again, two passes over every weight tensor that changed nothing; the epoch's loss is summed in one pass instead of three; the training accuracy no longer copies the model's output into a flat layout and back on every batch; and the training trace stamps its events without formatting the time and thread on each one. A step of a small Dense network (64-128-64-10, batch 128) makes about a fifth fewer GPU launches (124 to 98 on a GTX 1050 Ti) and went from about 3.5 ms to about 2.7 ms on the CPU, with the same losses.
