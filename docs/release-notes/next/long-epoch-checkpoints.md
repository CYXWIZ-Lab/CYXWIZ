kind: added
area: training
page: user-guide/training/checkpoints-and-early-stopping.md

**A long epoch keeps a resume checkpoint inside it.** A run wrote its resume checkpoints only at epoch ends, so a crash or a power cut in an epoch of hours lost all of it. With resume checkpoints kept, the run now also writes one inside the epoch once 15 minutes have passed since the last one, at the next finished optimizer step (the Data Loader's new **Checkpoint every (minutes)**; 0 = only at epoch ends; graphs saved before get the 15 minutes too). The next checkpoint replaces it, so **Keep resume checkpoints** still counts epoch ends.
