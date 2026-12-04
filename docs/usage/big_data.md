# Data bigger than memory

The Engine keeps a table in memory only while it fits a **data budget**. A
larger table stays a Parquet file on disk, and the steps of a Data Pipeline
read it from there: SQL steps through DuckDB, streaming steps one row group
at a time. A step that needs every row at once stops before loading and says
how much memory it would need.

## The data budget

**Preferences > General > Data > Data budget (MB)**. 0 (the default) uses half
of this PC's memory; the line under the field shows the budget in use and the
table size above which tables stay on disk (a quarter of the budget). The
setting is Engine-wide and applies at once.

The compute device keeps its own share: starting it takes about 1 GB, so data
may use at most this PC's memory less 1 GB, whatever is set. A second line
under the field says so ("The compute device takes about 1.0 GB of this PC's
47.9 GB when it starts; data may use at most 46.9 GB."), and a budget above
that is used as the most, with a warning ("58.6 GB is more than that: data
gets 46.9 GB.").

The budget decides:

- **Loading**: a Data Input whose table is larger than a quarter of the budget
  is kept on disk. A Parquet file is opened in place (never copied); a CSV is
  converted once to a Parquet file in the project's `cache/ingestion` folder,
  in blocks sized from the budget. Selecting columns of a large Parquet file
  writes only those columns, one row group at a time. The Data Input's Memory
  tab option **Force disk-backed cache** keeps any file on disk.
- **One copy per file**: a table in memory is held once. When the same file is
  loaded again with the same options (Apply on the Data Input, then a run of
  the graph, or the other way round), the second load shares the table that is
  already there ("Shared with ... (already loaded)" in the log) instead of
  reading the file again. A changed file, or other options (columns, rows,
  delimiter, missing values), is read again.
- **Results**: a step's result larger than a quarter of the budget stays a
  Parquet file in `cache/pipeline/results`; a smaller one is in memory as
  before.
- **DuckDB**: its memory limit is the budget, it uses one thread per 256 MB of
  budget, and sorts, joins and group-bys spill to `cache/duckdb_tmp` instead
  of failing. Each DuckDB spills to a folder of its own there, removed when it
  closes.
- **Branches**: steps on different branches of a graph run at the same time
  (up to four at once): a step starts as soon as the steps it reads are done.
  Steps running at once share the budget: with two running, each gets half
  for DuckDB and for reading a table on disk whole. A step alone has all of
  it. When a step fails, nothing new starts; the steps already running finish
  and the run reports the failing step's error. Two branches reading the same
  table share one copy, and two exports to the same file write it one after
  the other.

## How each step reads a large table

| Steps | How | Memory |
| --- | --- | --- |
| SQL step, Filter Rows, Select Columns, Sort, Join, Group By, Remove Duplicates, Fill Missing, Value Counts, Binning, Text Clean, Polynomial Features, Rule Engine, Unit Converter, Unpivot, Row Appender, Cell Extractor / Updater, String Manipulation, Math Formula, Calculator | DuckDB reads the input in place (a table in memory through its Arrow scan, a table on disk from its file) and writes a large result to a file | within the budget |
| Standard, Min-Max and Max-Abs Scaler, Log Transform | one row group at a time (a scaler fits on all rows first, then scales) | one row group |
| Checks (row count, allowed values, not empty, range) | one row group at a time; the rows pass through uncopied | one row group |
| The `unique` check | one DuckDB query (group by the columns) over the file; the rows pass through uncopied | within the budget |
| Export CSV / JSON / Parquet, Data Output, and Export in the SQL Workbench | write the table one row group at a time (a table in memory in one go), hashing the file as it is written for the lineage | one row group |
| Models, clustering, PCA, Robust Scaler, and other steps | read their input whole when it fits | stop before loading otherwise |

When a step must read its input whole and it does not fit, the run stops
before loading, for example:

> K-Means: its input (5,111,808 rows) is on disk and needs about 2.0 GB of
> memory to read, over the data budget of 256 MB. Select fewer columns in
> Data Input, or raise the data budget in Preferences > Data.

## Training on a large table

A Data Input kept on disk can feed training:

- **Steps before the Data Loader** (Standard and Min-Max Scaler, Log
  Transform, Text Tokenizer, checks) run one row group at a time: each fitting
  step reads the file once to fit, then one last pass writes the prepared
  table to a Parquet file the pipeline run keeps while a dataset uses it;
  training reads that file.
- **Text classification on disk**: the Text Tokenizer (its vocabulary and
  padding settings) counts its vocabulary a row group at a time, then writes
  each row group's `tok_0 ... tok_n` and `y`. The result is the table it makes
  in memory: the same vocabulary, the same token ids, the classes numbered in
  file order (their names kept for Run Test). This works with a Word,
  Whitespace or Character tokenizer, or with any tokenizer given a saved
  vocabulary file (`vocab_file`; with *build if missing* the counted
  vocabulary is saved there). A step that needs every row at once (ByteBPE or
  WordPiece without a saved vocabulary, a vectorizer, PCA, the Robust Scaler)
  stops the run before training with the reason, for example:

  > 'Text Tokenizer' needs every row at once, and 'corpus' is kept on disk.
  > Before the Data Loader a table on disk runs only steps that stream
  > (Standard Scaler, Min-Max Scaler, Log Transform, Text Tokenizer with a
  > Word, Whitespace or Character tokenizer or a saved vocabulary, checks);
  > raise the data budget (Preferences > Data) to load it in memory.

- **Text labels on disk** (a label column of `no` / `yes`, `cat` / `dog`)
  are numbered in sorted order as in memory and give the same targets for
  every loss: 0 / 1 for BCE and BCE With Logits, the class number for Cross
  Entropy.
- **A table on disk** trains a row group at a time, with the Data Split
  made row by row by the same rule as in memory, so the same rows land in
  Train, Validation and Test either way: with the Split's **Shuffle** on (its
  default), each row's share is drawn by the Split's seed (each class's
  shares with **Stratified**, the whole table's without), like scikit-learn's
  `train_test_split`; with it off each class (or the table) fills Train, then
  Validation, then Test in file order. The Data Loader's shuffle orders the
  batches and has no say in the split. Without a Data Split the rows are
  split by the same rule at 80 / 10 / 10 with seed 42, shuffled. A file that
  carries the data steps' marks (a prepared result kept on disk, see below)
  keeps them, as a table in memory does. The draw is the same on
  Windows, Linux and macOS. The split takes one byte of memory per row (100 MB for 100
  million rows). **Class balancing** in the Data Loader works on disk with
  the same modes and targets as in memory (oversample, undersample, weighted
  sampler; min, median, a number or the largest class): one pass over the
  label column counts each class, and each epoch every train row is served
  as many times as a seeded draw gives it as its row group is read, with no
  list of rows kept. Oversample to 560 rows of a 240-row class serves each
  row twice and a different 80 of them a third time each epoch. Not with a
  time-series split (a warning says so).
- **Shuffled batches mix row groups.** When the Data Loader shuffles, each
  epoch orders the row groups from its seed and keeps several in memory: as
  many as fit in a quarter of the data budget, at least 4. Every row of a
  batch is drawn at random from all the rows left in them, and a row group
  that runs out is replaced by the next one, so each row is still served
  once an epoch. The run log names the window ("batches mix rows of 4 of 40
  row groups at a time"). A file sorted by class mixes only as far as the
  window reaches: when most row groups hold one class, a warning says so;
  shuffle the rows before saving the file, or raise the data budget.
- **Steps learn from the Train rows.** In a training graph with a Data
  Split, the pipeline run marks each Data Input row Train, Validation or
  Test by the same rule (a hidden `__partition__` column), before the first
  step. The steps that learn from the data learn from the Train rows only and
  then change every row, like scikit-learn's `fit(X_train).transform(X)`:
  the scalers and the Quantile / Power transforms, Fill Missing (mean,
  median, most frequent), Target Encoder (the Validation and Test labels
  never reach the encoding; a category with no Train row gets the Train
  mean), PCA, Truncated SVD, Whitening and Linear Solve (their directions
  or x come from the Train rows; see [Linear algebra](linear_algebra.md)),
  TF-IDF and Count (a word seen only in Validation or Test rows is
  not a feature; the IDF counts Train documents) and the Text Tokenizer's
  vocabulary. Training then reads the same marks, so the rows a step learned
  from are the rows the model trains on. The marks are not data: steps that
  pick columns themselves skip them, Unpivot keeps them with each row, and
  exports (Data Output, Save Dataset, CSV / Parquet / JSON) leave them out.
  Not marked: a graph without a Data Split, a time series, a Split with
  neither Shuffle nor Stratified and no supplied input (the rows keep their
  order), and a table kept on disk (a warning says its steps learn from
  every row).
- **Steps that still learn from every row.** The clustering steps
  (K-Means, DBSCAN, Hierarchical, GMM), the Outlier Detector and the classic
  models (regression, trees, Naive Bayes, KNN, Logistic Regression, SVM)
  cannot learn from the Train rows only yet. Placed before a Data Split,
  they learn from the Validation and Test rows too, and Compile warns:
  "'Groups (K-Means)' learns from every row before the Data Split, the
  Validation and Test rows too (it cannot learn from the Train rows only
  yet), so their scores read better than new data would" (*CW-C-0206*).
  Training still runs; the Validation and Test scores are then optimistic.
- **Supplied Validation / Test inputs** (a Data Input on the Split's
  Validation or Test pin) go through the same steps. Their rows join the
  training input's rows (Validation, then Test) before the first step, so
  each step learns from the Train rows and transforms the supplied rows
  with what it learned, then training reads them from the prepared table:
  "the Validation input's 48 rows join 'ds_datainput_1'", "Training reads
  the supplied Validation rows from 'ds_operator_StandardScaler_5'". The
  supplied rows take the training input's columns by name; extra columns
  are left out, a supplied label column with another name stands for the
  training label, and numbers of different widths are widened alike. A
  supplied input without one of the training input's columns stops the run
  ("Validation input has no column 'a' (it needs the training input's
  columns)"). A step between a supplied input and the Split is refused
  (compile). Not yet: a supplied input kept on disk is read as it is,
  without the steps (a warning says so), and so are the supplied inputs
  when the Training branch has more than one Data Input (a Join). Its rows are prepared with the
  training rows, so the check for rows shared between Train and the
  supplied input does not run for it. Label and Ordinal Encoder
  number the categories of every row (no label is learned). Changing the
  Split's shares, seed, label or Stratified prepares the data again.
- **Causal-LM token windows** (a `tokens` list column) on disk are read a
  few row groups at a time while training: memory holds those row groups'
  windows. When shuffling, each epoch orders the row groups from its seed and
  reads them as many at a time as the data budget allows (as above, at least
  4), the windows of all of them mixed; without shuffling, one row group at
  a time in file order. Validation and Test windows come from datasets of their own (a Data
  Split with named inputs). A share left to cut from the training set (for
  example a 10% test share beside a Validation input) is refused on disk with
  the reason; set it to 0 or give it an input of its own.
- **A server node** (remote training) does the same: a Parquet file a job
  brings that is larger than a quarter of the node's data budget stays on disk
  and is read a row group at a time, for tables and for token windows.

## Running again

A graph run again reuses every step whose settings, inputs and source files
did not change ("Using cached result"), so only the changed part runs. A step
that writes a file (an export) always runs, and so does a step after a
changed one.

## What to expect

Memory stays about the same whatever the size of the data; time grows with
it. Measured with a 256 MB budget:

| | 1 GB CSV (5.1 M rows) | 5 GB (25 M rows) | 20 GB (100 M rows) |
| --- | --- | --- | --- |
| open the Parquet file | 0.1 s | 0.0 s | 0.1 s |
| SQL filter | 0.9 s, 131 MB | 4 s, 45 MB | 33 s, 91 MB |
| group by | 0.2 s, 29 MB | 0.7 s, 28 MB | 3 s, 60 MB |
| sort every row | 21 s, 354 MB | 98 s, 358 MB | |
| convert the CSV | 11 s, 210 MB | 52 s, 216 MB | 22 min, 274 MB |

The Standard Scaler, streamed with a 1 GB budget, peaks at about 1.15 GB at all
three sizes (most of it the device). Without a cap the steps run 3-4 times
faster than before this change.

- **The GPU or CPU device needs memory of its own**: starting ArrayFire (any
  backend) takes about 0.5-0.9 GB on top of the data. The budget never takes
  the last 1 GB of this PC's memory, so the device always has room to start.
- **A second machine**: on a 16 GB laptop with Intel Iris Xe, the same 1 GB set runs every step under a 512 MB
  cap (data budget 256 MB) with about the PC's memory: filter 1.4 s / 129 MB, group by 0.2 s / 19 MB, a sort of
  every row 34.6 s / 308 MB (the PC: 21.3 s / 354 MB). The cap, not the machine, bounds the memory; the slower
  disk shows in the time of steps that spill.
- **Time grows with the data**, disk space too: a sort or a join of a large
  table writes temporary files about the size of its input.
- A tool for measuring: `cyxwiz-bench-out-of-core` (in the build's `bin`
  folder) generates test tables and runs these steps under a memory cap.
