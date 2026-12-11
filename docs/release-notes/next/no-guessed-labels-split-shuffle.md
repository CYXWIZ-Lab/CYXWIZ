kind: changed
area: training
page: user-guide/training/labels-and-targets.md

A label is never guessed from a column's name, and the Data Split has its own Shuffle setting. Results of runs that relied on either change once.

Labels. The label is the column you pick on the Data Input (or on the Data Split, whose Label column wins). **(none)** means no label. Before, with nothing picked, the Engine took the first column named label, class, target, y, digit or category, with a note in the compile report, and training did the same when the picked column was missing from the table. Now:

- A graph that needs a label (it has a loss) and has none stops at compile with the fix: pick a Label column on the Data Input, or on the Data Split. The Data Input dialog still offers a column that looks like the label, with **Use it**.
- A graph with no loss (clustering, statistics, a preview) needs no label and gets none; every numeric column is an input.
- A label column missing from the table at run time (renamed or removed by a step, or another file under the same name) stops the run and names the column and the table's columns. It is not replaced by another column.
- Kept: targets a step makes (the Time Series Window's `y`, causal language-model targets), labels from image and audio folders, and the label a Text Tokenizer, vectorizer or projection step writes out as `y` when it took the label as its Label column.
- A Validation or Test input with no Label column of its own is read by the training input's label column.

Split. The Data Split has a **Shuffle** setting (on by default): on, the rows are shuffled by the split's seed before they are cut into training, validation and test; off, they are cut in file order. Time series are always cut in time order. Before, the Data Loader's Shuffle decided this, so turning batch shuffling off also turned a random split into a file-order one. The Data Loader's Shuffle now only orders the batches. This holds for tables in memory and on disk, sparse features, images, audio and text sequences.

Without a Data Split, the rows are split by the same seeded rule at the default shares (80 / 10 / 10, seed 42), shuffled. Before, validation was the last rows of the file and there was no test part: a file sorted by class validated on one class. Cross-validation and learning curves of such a graph now leave its test rows out of the folds, as they do with a Data Split's test share.

Also: a split that cannot be made (for example a stratified split over a label with empty cells) now stops the run with the reason instead of falling back to a file-order cut; and a table kept on disk keeps the partition the data steps marked, as a table in memory does.
