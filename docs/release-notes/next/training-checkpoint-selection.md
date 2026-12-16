kind: fixed
area: training
page: user-guide/training/checkpoints-and-early-stopping.md

A warm start from a run folder now uses the same best checkpoint for fitted statistics and weights even if a newer best appears during setup. Resuming or warm starting with a row batcher also avoids opening and verifying the entire format 2 checkpoint twice.
