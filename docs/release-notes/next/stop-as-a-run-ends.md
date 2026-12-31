kind: fixed
area: training
page: user-guide/training/checkpoints-and-early-stopping.md

**A Stop pressed while the last epoch ends is a stopped run everywhere.** When early stopping or a limit ended the run in the same moment, the Training Dashboard called it complete while the run's saved record called it cancelled, and the best checkpoint was not loaded back. Both say now that it was stopped.
