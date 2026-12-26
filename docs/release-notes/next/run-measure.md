kind: changed
area: training
page: user-guide/training/checkpoints-and-early-stopping.md

**One way to show what a run is judged by.** A run's own measure (a time-to-event run's C-index today) now goes through one mechanism from the epoch's log line to the Dashboard, the best checkpoint, early stopping, Run Test, the test export and the resume checkpoints.

- The Console names the leading epoch after each validation of such a run: `Best so far: epoch 21, val_c_index=0.731`.
- A resumed run draws the C-index of its earlier epochs again, and a stop for lack of improvement says "the validation C-index did not improve for 3 epochs".
- A loss below 0 (a loss in dB) is a validation loss like any other: the Dashboard, the Console and the best epoch no longer read it as "did not validate".
- **Plugins:** in `OnEpochEnd` and `ShouldStopEarly`, `val_loss` is NaN, no longer -1, when the epoch did not validate. Test it with `std::isnan`.
