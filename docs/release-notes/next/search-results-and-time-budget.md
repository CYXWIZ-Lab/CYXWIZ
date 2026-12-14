kind: fixed
area: training
page: training/hyperparameter-search.md

Hyperparameter search now rejects invalid ranges and overflowing grids, excludes
non-finite scores from best-result selection, and passes its wall-clock deadline
to the active trial's cancellation checks. Completion callbacks can read search
results without reentering a locked mutex; callback exceptions are logged without
terminating the search worker.
