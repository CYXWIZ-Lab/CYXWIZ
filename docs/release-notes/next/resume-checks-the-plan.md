kind: fixed
area: training
page: concepts/seeds-and-reproducibility.md

Resuming a run from a checkpoint now checks that the run continues the same plan and refuses a difference by name ("the batch size is 12; the checkpoint's run trained with 6"): the data files (a file that moved, grew or was rewritten), the Data Split's parts, the batch size, gradient accumulation, the optimizer and its settings with the learning rate, the loss and its settings, and the epochs when the learning rate schedule is laid over them. Before, only the graph was compared: a changed batch size or data file resumed and was reported as exact, and a changed learning rate was silently replaced by the checkpoint's. More or fewer epochs at a constant rate continue, with a line in the log. A run continued on another type of device (CUDA to CPU) continues but is no longer reported as exact, and its record says why.
