kind: changed
area: training
page: user-guide/training/checkpoints-and-early-stopping.md

**A resumed run says so on the Training Dashboard, and Resume a run lists every kept checkpoint.** The header of a run continued with **Train > Resume a run...** now says which epochs its time covers ("All 4 epochs (resumed after epoch 2; epochs 3-4 in 14s)"); before, it read "All 4 epochs in 14s", the time of the resumed part only. The line under it adds "resumed after epoch 2, exact" or "not exact" (hover for why), and **Run details** has a **Resumed** row. With **Keep resume checkpoints** above 1, **Resume a run...** lists each kept resume checkpoint as its own row, newest first; before, it listed only each run's newest.
