kind: fixed
area: training
page: main-window/training-dashboard.md

**The Runs table claims no accuracy for a run that has none.** A regression run used to show "0.00%" as its best validation and test accuracy, and 0 in the exported CSV, as if every answer were wrong. The cells now say that the run has no accuracy, and the CSV leaves those columns empty. The same goes for time-to-event, sound and matching pairs runs, which show their own measure there instead ("mean recall 72.1 % at epoch 12"), also in the CSV; and for plugins: `train_accuracy` and `val_accuracy` of a training hook are below 0 when the run has none.

The table also sorts such runs by their own measure, best first, where it went by their losses before. And a run you stop during its held-out test has no test result: it used to show the loss of the rows it had read until then as that of the whole test.
