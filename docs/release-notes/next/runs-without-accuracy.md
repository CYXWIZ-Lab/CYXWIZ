kind: fixed
area: training
page: main-window/training-dashboard.md

**The Runs table claims no accuracy for a run that has none.** A regression run used to show "0.00%" as its best validation and test accuracy, and 0 in the exported CSV, as if every answer were wrong. The cells now say that the run has no accuracy, and the CSV leaves those columns empty. The same goes for time-to-event and sound runs, and for plugins: `train_accuracy` and `val_accuracy` of a training hook are below 0 when the run has none.
