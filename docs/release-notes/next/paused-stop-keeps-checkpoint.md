kind: fixed
area: training
page: reference/user-files.md

A paused run that is stopped with a checkpoint now keeps the batch it paused on. Before, the stop ended the pause and the epoch with no checkpoint saved, so the run could only continue from the end of the epoch before (a Server Node job paused when its reservation ran out lost the epoch's batches so far). With gradient accumulation, a run paused between two optimizer steps first finishes that step, then saves. A run held at a Studio Debugger breakpoint and stopped with a checkpoint now trains and keeps the batch it was held in, too.
