kind: changed
area: training
page: main-window/data-split-and-loader-dialogs.md

**The Data Loader's settings now work for tables**, in memory, on disk (Parquet) and sparse, and for token sequences and time series. A run with **Rows to use** set to a share was marked as a try, and still trained on every row of a table.

- **Rows to use**, **Batches an epoch**, **Views of a row** and **Batch size to validate** apply to all of them. A table on disk uses the same rows as in memory.
- **Weight column** draws the rows of a table as often as its number says. The column is no longer an input of the model. A negative or an empty value stops the run, with the column and the row.
- **Rows per class** applies to tables in memory and sparse features.
- **Similar lengths together** and **Count by**: **Length** (in tokens) apply to token sequences.
- A setting the data cannot follow stops the run with the reason, before it trains.

With the settings off, every batch of a run is the one it was, bit for bit.
