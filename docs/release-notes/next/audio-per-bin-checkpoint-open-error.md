kind: fixed
area: training
page: user-guide/training/audio.md

A resume or warm start from a checkpoint that could not be opened failed with the wrong reason when the graph's Normalize scales Per bin. The message said the per-bin statistics "were not kept with it: train again". It now gives the reason the checkpoint cannot be opened. A warm start that names a run folder also failed this way. It now takes the statistics of that folder's best checkpoint, as it already took the checkpoint's weights.
