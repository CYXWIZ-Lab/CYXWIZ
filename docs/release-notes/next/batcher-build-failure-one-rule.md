kind: changed
area: training
page: user-guide/training/metric-learning.md

**Data that cannot be split ends the run the same way for every kind of data.** When the run cannot build its batches (a table whose label column is missing, a split that cannot be made), the Training Dashboard now says `Failed: dataset_batcher_setup_failed: <why>` for tables, as it already did for images and audio. Before, a table's failure ended with `Training failed` and the cause after it. A Pair / Triplet Dataset Builder on data it cannot sample now says which data it takes: one table that the run splits.
