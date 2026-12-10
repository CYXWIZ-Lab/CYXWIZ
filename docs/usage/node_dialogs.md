# Node dialogs

Double-click a node (or right-click it and choose **Configure...**; Data Studio
has **Open dialog**) to open its dialog.
The node's settings are saved into the graph when you press **Apply** or
**OK**.

## The buttons every dialog shares

- **Cancel** puts back the settings the node had when the dialog opened and
  closes it. It is always available, also while the dialog is loading.
- **Apply** saves the settings and keeps the dialog open.
- **OK** saves and closes.

While a dialog is loading or running something (a Data Input load, a Data
Convert run), Apply and OK are off; hover them to see why. Dialogs that know
when you changed something (Embedding, Word Embeddings) keep Apply off until
you do ("Nothing changed").

A file field is a path box with **Browse...** beside it; typing a path works
as well as browsing.

## Data Input

Data Input reads a file or a folder: a table (CSV, TSV, JSON Lines, Parquet,
Feather, Arrow / IPC, a ZIP of text documents, a dataset in an HDF5 file),
text, a token-tagging table, a time series, a folder of images or a folder of
audio. Databases come in through Data Studio's SQL Workbench, not through Data
Input.

### Formats from plugins

A plugin can add a table format (for example ARFF, with the example plugin
*Example Data Formats*). While the plugin is loaded, its formats are in the
**Format** list as *&lt;name&gt; (plugin)*, in **Browse...**'s file types,
and picked by the file's extension, so a file of such a format behaves like
any table: Preview after Apply, Data Studio, SQL, training. A format the
Engine reads itself wins over a plugin's for the same extension; choose the
plugin's in **Format** to use it instead.

On Apply the Engine reads the file through the plugin once and keeps a
Parquet copy in the project's cache; it reads that copy again until the file
or the plugin's version changes. Large files stay on disk like a large
Parquet file. A graph that uses such a format needs the plugin: without it,
Apply says *This format comes from a plugin that is not loaded*. Remote
training receives the loaded table, so the remote computer does not need the
plugin.

### Table format options

- **Quote character** (default `"`): a value inside it may hold the
  delimiter and line breaks; a doubled quote inside is one quote. Leave it
  empty to read quotes as ordinary text. Preview, Apply and pipeline runs use
  the same character.
- Files are read as UTF-8; a byte order mark at the start is skipped.
- **Limit Rows** skips the first rows and caps how many are loaded. To keep
  only some rows, filter them in Data Studio's Prepare step or with a Filter
  or SQL node.

### HDF5 files

An HDF5 file (`.h5`, `.hdf5`, `.hdf`) holds groups and datasets; Data Input
loads one numeric dataset as a table. The Source tab shows the file's
hierarchy (name, shape, type; open a group to go into it, the arrow goes back
up). With **Data** chosen above it, click the dataset to load; with
**Labels**, the dataset of class labels (optional). The paths are also in
**Data path** and **Label path (optional)**, to type. **Preview** shows the
selected rows, a page at a time. Apply stays unavailable until a dataset is
chosen ("Choose the dataset to load in the HDF5 hierarchy").

- The data is a rank-1 dataset (one column, named `value`) or a rank-2 one
  (rows x columns, named `col_0`, `col_1`, ...), of integers or float32 /
  float64. The labels are a rank-1 dataset with one value per row; they are
  the last column, `label`, and the node's label column.
- Apply reads the dataset into memory, at most 256 MB; a larger one is
  refused with the estimate. Training and graph runs read the same dataset
  from the node's settings, so a reopened project needs no new Apply.
- Not loaded (refused with the reason): rank 3 and up (image stacks such as
  N x H x W x C), strings and compound types, virtual or external storage,
  and labels whose row count differs from the data's.

Example: `examples/datasets/metric_blobs.h5` holds the `metric_blobs.csv`
table, the features in `/blobs/features` (480 x 8, float32) and the class in
`/blobs/labels`; `make_metric_blobs_h5.py` beside it writes it with h5py.
The template `examples/cyxgraph/blobs_hdf5_classifier.cyxgraph` trains a
classifier from it.

### Text needs a node that turns it into numbers

Data Input loads text and its label; a node after it turns the text into
numbers: a **Text Tokenizer** (word ids), a **TF-IDF** or **Count**
vectorizer, or **Word Embeddings**. Compile refuses a text input that reaches
the model without one (*CW-C-0203*, "gives text, and nothing turns it into
numbers") and offers **Add a Text Tokenizer**: it adds the node after the
Data Input, takes over its links, fills in the text and label columns and
opens its dialog.

Data Input's Text options set only the layout and the text and label
columns. Under **Preprocessing (done by nodes)** the dialog names the nodes
after it that turn the text into numbers (*Tokenized by Tokenizer (word),
vocabulary sentiment_analysis_vocab.txt, 64 ids per row*), with **Open it**
and **Show on canvas**, or offers **Add a Text Tokenizer**. A new Text
Tokenizer takes its text and label columns from the Data Input before it.
Apply reads the texts (an empty text is not a sample) and builds no
vocabulary: the sentiment CSV loads in about 3 s (52,681 samples, 7
classes, 30.4 MB).

### Images need a Resize, audio a feature node

Data Input only loads images and audio. A **Resize** after the Data Loader
sets the size every image is decoded at; Compile refuses an image graph
without one (*CW-C-0204*) and offers **Add a Resize**. Audio features come
from a **Mel Spectrogram**, **Spectrogram** or **MFCC** node after the Data
Loader; Compile refuses an audio graph without one (*CW-C-0205*) and offers
the three. The added node goes after the Data Loader's data output (the
labels keep their link) and opens its settings.

Data Input's Image options set only the layout, the folder and (flat
layout) the labels CSV; its Audio options the layout, folder, labels CSV,
sample rate and length ("seconds, padded or cut"). Audio is always mixed to
mono. Under **Preprocessing (done by nodes)** the dialog names the Resize
(*Resized by Resize 64x64, 64 x 64*) and Normalize nodes, or the audio
feature node, with **Show on canvas** (and **Open it** for nodes with a
dialog); when one is missing it offers **Add a Resize**, **Add Normalize**
(after the Resize) or **Add Mel Spectrogram / Spectrogram / MFCC**. An image
folder holds nothing in memory: when training starts the images are decoded
once at the Resize size into cache/images (see image_transforms.md).

### The data strip and the tabs

Above Data Input's tabs a strip says what the node loads and how far it got,
on every tab: the file or folder, its state (*Not loaded*, *Loading: ...*
with the seconds so far, *Loaded in 1.79 s as sentiment_mental_health
(text)*, or a red *Not loaded* with the reason and what to do), the counts
(*52,681 samples, 7 classes, 30.0 MB on disk*) and how the data is held
(*30.4 MB in memory*, *kept on disk (Parquet ...)*, *decoded once at
the Resize size into cache/images when training starts*). When an Apply fails while an earlier load stays, the
strip keeps the earlier load and says the last Apply failed.

The tabs are **Source**, **Preview**, **Profile**, **Rows and columns**
(which columns to load, then the rows to skip and the row limit; not shown
for an image or audio folder, which has no rows to read), **Memory** and
**Audit**. An image folder's Source tab has **Class names** once it is
loaded: a row per class (its label in the CSV, or its folder) with a name to
type and a **suggested** one, the file-name prefix every file of the class
shares (*cat* for `cat.1.jpg`, *dog* for `dog.1.jpg`) when each class has its
own. **Use suggested** fills them in; Apply saves them with the node (an
empty name keeps the label) and every screen and the index's label_name use
them at once, without loading the images again. Class indices do not change:
they follow the labels, sorted (numbers as numbers).
For an image folder, **Preview** shows its first 24 images with
their class once it is loaded (Explore > Images in Data Studio shows them
all), and **Profile** shows the image profile (counts, classes, sizes,
prepared sets; see Data Studio > Profile).

### Source: the file or folder, then how its rows are used

**1. Source** has one field, **File or folder**, with **Browse file...**
and **Browse folder...**. Under it, **Detected** says what it is:

- a file: its format and columns (*CSV table, 30.0 MB, 3 columns: (unnamed),
  statement, status*), with **Format options** (format, delimiter, header
  row, decimal separator, quote character, missing values; a ZIP's member
  list). Change the format only when the extension is wrong.
- a folder: what its files are (*Image folder: flat folder, 25,000 images*,
  or *2 class folders (cat, dog)*), with **Scan again**.

**2. Use the rows as** offers only the uses that fit the source. A table
file can be used as **Table** (a label column; every other column is an
input feature), **Text** (a text column and a label column), **Token
tagging** (token, tag, POS and sentence columns) or **Time series** (a
label column and a **Time column**: the rows are put in that column's order
on load, missing times last, so windows and a chronological split follow
time; a column named date, time, timestamp, datetime or ds is offered with
**Use it**; with none the rows keep the file's order; the strip then reads
*as sales (time series by date)*; a table kept on disk cannot be put in
order and the load says so). A folder of images is used as images (**Labels from**: class folders, or a
flat folder and a labels CSV), a folder of audio as audio (labels, sample
rate, length), a folder of text files as text. Training, validation and
test roles come from the graph's Data Split, not from this node.

**The label column is the one you pick.** **(none)** means the table has no
label: every numeric column is an input. A column named label, labels,
class, target or y is offered beside the picker (*'class' looks like the
label*, **Use it**), but nothing takes a column by its name for you:

- A graph with a loss needs a label. With **(none)** it does not compile,
  and the error names the fix: pick a Label column on the Data Input, or on
  the Data Split (its Label column wins, for a label a step before it makes
  or renames).
- A graph with no loss (clustering, statistics, a preview) needs no label.
- When the picked column is not in the table training reads (a step renamed
  or removed it, or another file was loaded under the same name), the run
  does not start and the message names the column and the table's columns.
  No other column stands in for it.
- A step that takes the label as its own **Label column** and builds a new
  table (Text Tokenizer, Count / TF-IDF Vectorizer, the projection steps)
  writes it out as `y`; training reads it there.
- A Validation or Test input with **(none)** is read by the training
  input's label column.

**How a class label is read.** When the loss reads classes from the label
column (Cross Entropy, NLL, Focal, a binary loss on a text label, pair and
triplet class ids), training reads the column once before the first batch
and takes the classes from the **Train** rows:

- **Whole numbers 0 to K-1** (K: the model's class outputs, the last
  layer's units or the One-Hot node's count) are the class numbers as they
  are.
- **Other whole numbers** (1 to 3, -1 and +1, codes such as 100 and 200)
  are numbered in number order: 1, 2, 3 become classes 0, 1, 2, and the
  numbers stay the class names.
- **Text** is numbered in sorted order (`delta`, `east`, `north`). Texts
  that are all whole numbers sort as numbers: `1`, `2`, `10`.
- Empty cells, NaN and empty texts are missing labels: training refuses
  them and names the column and the rows (fix: a Row Filter with
  `<label> IS NOT EMPTY`).

Training does not start, and the message names the column, the value and
its rows, when:

- a label is a fraction (`1.9`): a class label is a whole number or a text.
  To predict the number, use a regression loss (MSE, L1, Huber);
- the Train rows hold more different values than the model's K class
  outputs (often an id or a measurement picked as the label);
- the Validation or Test rows (of the split, or a supplied Validation or
  Test input) hold a class the Train rows do not have. With class numbers
  0 to K-1, every number below K is a class of the model: such a row is
  kept, and the run log warns that the model never learns that class from
  Train (it names the column, the part, the class and its rows).

A regression loss reads the label's values as they are, fractions
included. A graph with no loss, a forecast window and a language model's
next tokens read no class label.

**What the loss trains on.** The loss decides the targets, the same for a
table, a sparse set, images and audio:

- Cross Entropy, NLL and Focal train on the class numbers, as PyTorch's
  losses take them, whether or not the graph has a One-Hot node (the
  One-Hot node only states the class count). With **mixup** or **cutmix**,
  Cross Entropy trains on the mixed class shares instead.
- A binary loss (BCE, BCE with logits) trains on the 0 or 1 of each row.
- A regression loss (MSE, L1, Smooth L1, Huber) trains on the values. On
  images and audio it reads the numbers of the labels CSV: ages `7`, `21`
  and `35` are the targets 7, 21 and 35. Class folders named by numbers
  (`7/`, `21/`, `35/`) are read the same way, as those numbers. Folders
  named by words (`cat/`, `dog/`), or a CSV of names, with a regression
  loss do not start; the message names the loss and the data. The model
  then needs one output.
- Other losses (Dice, Tversky, Jaccard, a plugin loss on classes) train on
  one-hot rows.

**Padded tokens (token tagging, language models).** The sentences of a batch
are padded to one length. The padded tag positions, and a language model's
positions without a next token, hold one id that is no target: the loss's
**ignore_index** (Cross Entropy, NLL; `-100` by default, as in PyTorch). The
loss skips those positions, and the token accuracy and entity scores leave
them out. An **ignore_index** on the NER Sequence Builder or the Data Loader
gives way to the loss's when the loss sets one (the run log says so): a
builder at `-1` beside a loss at `-100` pads with `-100` and trains exactly as
`-100` on both. The builder's value is used when the loss sets none, and in
the builder's Data Studio preview table. Run Test of a language model does not
start when the graph's ignore_index changed since the model trained.

**A supplied Validation or Test input and a scaled target.** When a
fitted Standard Scaler scales the target on the Training branch, a
Validation or Test input on the Data Split's pins that the branch's steps
do not transform gets the same scaling on its targets (fitted on the Train
rows), and the run log warns, naming the input. Its other columns are read
as they are.

**Class weights (Cross Entropy).** The loss node's **Class weight mode**:

- **none**: every class counts the same.
- **manual**: the weights in **Manual per-class weights**, one per class
  output, in class order (`[1, 4]`).
- **balanced**: worked out from the **Train** rows when training starts,
  `n / (K x n_c)` (n Train rows, K class outputs, n_c Train rows of class
  c; scikit-learn's "balanced"). Five rows of class 0 and one of class 1
  give `0.6` and `3`. It is the same for every kind of data: a table in
  memory or on disk, a sparse set, images and audio (their folder or CSV
  classes). The run log shows the counts and the weights.

With weights the loss is the weighted mean, `sum(w[y] x loss) / sum(w[y])`,
as PyTorch's `CrossEntropyLoss(weight=w)` computes it with class numbers
as targets, with or without a One-Hot node (with mixup or cutmix, which
train on class shares, it divides by the number of rows). The Local Debug
step and the Smoke Run use the run's weights, worked out from the Train
part of their data, so the debug step's loss on a balanced graph is
Train's first-batch loss, and the Studio Debugger's **Loss and Metric
Explainer** shows the weights the step used, each beside its class name
(`class weights: delta 0.825, east 0.825, ...`). Run Test uses
the weights of the run that trained the model, so its loss on a balanced
graph is the test loss the Training Dashboard showed; a model loaded from a
checkpoint gets them worked out again from the training data's Train rows
(see [Testing a trained model](testing.md)).

Training does not start when **balanced** cannot be worked out: a class
with no Train rows (its weight would be infinite), or data with no class
labels to count (a forecast window, a graph whose loss reads no label
column). Set the mode to **none**, or give manual weights.

## Text Tokenizer

The tabs are named by what you decide:

- **Words**: the text and label columns, **Split into** (Spaces, Words,
  Characters, WordPiece, Byte BPE; Byte BPE adds its starting units and
  space handling) and **Lowercase first**. A vocabulary card shows the file
  the node uses (*sentiment_analysis_vocab.txt, 5000 tokens, min frequency
  5*), warns when entries are broken bytes from before 2026-10-16 (rebuild
  it), and has **Build and save vocabulary** and **Inspect file**.
- **Vocabulary**: source CSV, text column, minimum frequency, maximum size,
  the file and "build and save it when the file is missing".
- **Length**: the output (padded token columns, causal document windows,
  decode token IDs, round-trip check), maximum length, pad value, pad and
  cut.
- **Try it**: type a sample; its tokens show as you type ([UNK] in orange,
  hover for the id) with the count against the maximum length, and the ids
  and round trip under a disclosure.

Help for each field is the hover text on its label.

## Data Split

A bar shows the three parts with their rows from the graph's data (*train 80%
about 42,145, val 5,268, test 5,268*), above the Train / Validation / Test
sliders and their sum (Apply scales them to 1.00). **Shuffle** (on by
default) shuffles the rows before they are cut into the three parts, and
**Seed** sets that shuffled order: the same seed gives the same parts. With
Shuffle off the rows are cut in file order (Train first, then Validation,
then Test); a time series is always cut in time order. This is the split's
own setting: the Data Loader's Shuffle only orders the batches of each
epoch and never moves a row from one part to another. **Stratified** keeps
each class's share in every part. With a regression loss (MSE, L1, Smooth
L1, Huber) it keeps the share of each quantile bin of the target instead:
the training rows' targets are sorted and cut into 10 bins of equal rows
(one bin per 10 rows under 100 rows; over 1,000,000 rows the bin edges come
from every n-th row, at most 1,000,000), and each bin is split on its own.
A table in memory and the same table on disk give the same parts. A graph without a Data Split is split by
the same rule at 80 / 10 / 10 with seed 42, shuffled. A split that cannot
be made (a stratified split over a label with empty cells, for example)
stops the run with the reason. *From the graph* names the dataset and its samples, with
**Refresh from graph**; **Details** holds the resolved manifest (origins,
schemas, policy, source ids, leakage checks). An old graph using Data
Boundary v1 shows a caution and **Migrate graph to Dataset v2**.

## Data Loader

Six tabs: **Training** (epochs, validate every, batch size with about how
many batches an epoch has, seed, model seed, shuffle, drop the last short
batch), **Batches** (gradient accumulation, prefetch), **Balance** (class
balancing for training batches: mode, target per class, seed),
**Checkpoints** (best validation checkpoint, early stop patience, checkpoint
folder, start from an earlier checkpoint), **Generation** (samples the model
writes during training: prompts, chat template, stop texts, decoding, when;
see [Generation previews](generation_previews.md)) and **Advanced** (worker
threads, pin memory, report interval). The Data Loader is the one place
batching is set.

With gradient accumulation set to N, the optimizer takes a step after every
N batches, and once more at the end of each epoch for the batches left over,
so an epoch's gradients never reach the next epoch's first step.

**Report every** (Advanced) is how many batches pass between the training
loss and metrics the dashboard and the log show; 0 reports the first and the
last batch of each epoch only. Between reports the loss, accuracy, MAE and
RMSE are summed on the device, so training does not wait for them batch by
batch; validation and the final test read their sums once, at the end of the
pass. A loss that becomes NaN or infinite stops the run at the next report
(or the epoch's end), and the error names the batches since the report
before it; with **Report every** set to 1 it names the batch. The run's trace
(the Studio Debugger's training events) keeps a full event for each stage of
a report batch; every other batch adds only its stage times to the totals.
The **Health** gradient sizes are taken at the same points.

## Row Filter

**Keep the rows where** lists the conditions as rows: a column, an operator
in words (*is*, *is not*, *is more than*, *is less than*, *is at least*, *is
at most*, *is empty*, *is not empty*) and a value. *is empty* matches a
missing value, and for text also an empty string (a CSV's empty cell); the
two empty tests take no value. Rows after the first join with **and** or **or**
(*and* binds first: `a and b or c` keeps rows matching both a and b, or c).
**Add condition** adds a row; **Remove** takes one away (a filter keeps at
least one).

Once the step's input is known (the pipeline ran it, or it is a loaded Data
Input), the column is picked by name from its columns, each shown with what it holds (numbers, text, true/false),
and the value follows the column: a number box, a text box, or a true / false
choice. Text and true/false columns compare only with *is* / *is not* (and the
empty tests). Columns holding dates or lists are counted but cannot be
compared; a column with no name (a CSV's index column) is listed as
*(unnamed)* and cannot be picked. Before the
first run the column is typed by name, and the value's type is read from what
is typed (`5` is a number, `true` a true/false, anything else text).

**Runs as** shows the condition the step runs, for example
`"status" != 'Normal' AND "statement" IS NOT EMPTY`, and after a run how
many rows passed (*36,338 of 53,043 rows pass (last run)*, while the
condition is the one that ran); OK and Apply stay off, with the reason on hover,
until every row can run (a column picked, a number where the column holds
numbers, a column the input has). Reopening the dialog shows the saved
condition as rows again. A condition written by hand with brackets in
Properties does not fit rows: the dialog shows it as text to edit, with
**Start over with rows**.

## Data Output

**File** is the file the step writes, with **Browse...**; left empty, the
step writes to the project's exports folder, named after the table it reads.
**Format** is CSV or Parquet; switching it also switches the file's
extension. A relative file path shows **Relative to**: the project folder
(like Data Input paths) or the exports folder. **Writes to** shows the full
path the run will write, and after a run **Last run** shows the file it wrote
and when, or why it failed.

## Data Convert

Converts a table file to another format once, with an optional sidecar
manifest. Six tabs:

- **Source**: the input file with **Browse...** and its format (*Auto* reads
  it from the extension). An XLSX input adds the worksheet (blank is the
  first) and the start column; Plain Text notes that it gives one column
  named `text`.
- **Output**: the output file with **Save as...**, **Use the input's name
  with this format's extension**, the format (picking one switches the
  file's extension; a mismatch is flagged), and **When writing**: overwrite
  an existing file, create missing folders, write a conversion manifest
  beside it.
- **Options**: *Reading the input* (delimiter, detected or typed; decimal
  separator; header; line breaks inside quoted values; skip rows) and
  *Writing Parquet* (compression, row group size). Settings that do not apply
  to the chosen formats are dimmed with the reason.
- **Preview**: **Preview schema** reads the input in the background and shows
  its rows, columns, each column's type and whether it can be missing, and
  sample rows.
- **Run**: **Run conversion** (the tab's main button, with its progress), then
  the output path, rows written, columns, size and manifest. The write
  finishes even if the dialog closes; the footer's Apply saves the settings.
- **Log**: the messages of this dialog session, with **Clear**.

## Loss and last activation

A loss node does not have a dialog: its settings are in Properties. What it
takes depends on the loss, and compiling the graph checks it against the last
operation before the loss (the last activation or layer, looking through
**Output**, **Identity**, **Dropout**, **Flatten**, **Reshape**, **View**,
**Squeeze** and **Unsqueeze**). The messages appear in the compile report and
on the node.

| Loss | Raw scores (a layer, Tanh, ReLU and the like) | Sigmoid, Hardsigmoid | Softmax | Softmax, then Tensor Log |
|---|---|---|---|---|
| Cross Entropy, Focal Loss | trains | warning: remove it | left out (info) | trains |
| BCE with Logits | trains | left out (info) | refused | refused |
| BCE Loss | refused: add a Sigmoid, or use BCE with Logits | trains | refused | refused |
| NLL Loss | refused: add Softmax then Tensor Log, or use Cross Entropy | refused | refused | trains |
| MSE, L1, Smooth L1, Huber | trains | trains | trains | trains |
| Soft Dice, Tversky, Jaccard | warning: add a Sigmoid | trains | trains | warning |
| Triplet, Contrastive, Cosine Embedding | no check | no check | no check | no check |

- **Left out** means the loss applies that activation itself: the node stays
  on the canvas, the trained model does not run it, and the compile report
  says so on the node. Only the last operation is left out; a Softmax inside
  the model (attention weights, a gate) is part of the model.
- A Softmax over one output is always 1, so the model cannot learn: compiling
  refuses it for every loss. Use a Sigmoid, or no activation.
- A layer from an extension or a Python node, a merge (Add, Concatenate) or a
  tensor operation as the last operation is not checked.
- Cross Entropy, Focal Loss and NLL Loss need at least two outputs, and the
  **Output** node's class count must equal the model's output width.
- Code export (PyTorch, TensorFlow, Keras, pycyxwiz) leaves out the same
  activation, so the exported script trains the model the Engine trains.
  TensorFlow and Keras write the cross-entropy with `from_logits=True` (raw
  scores in).

### Labels against the outputs

When the run starts, the label column is read from the Train rows (see the
**Label column** hover): a fraction, more different values than the model's
class outputs, or a Validation / Test class the Train rows lack stops it.
Compiling the graph says the same earlier, on the **Data Input**, when it can
see what trains:

- a table loaded in memory, with no step before the **Data Split**: every row
  is read once (a fraction; more different values than outputs). A table read
  from disk (Parquet) and data that steps change first are checked when the
  run starts;
- an image folder: more classes than the class outputs (two for BCE) is
  refused;
- a regression loss (MSE, L1, Smooth L1, Huber) on one label column compares
  one value per row: its last layer needs one output.

More outputs than classes trains: an output no row has is never chosen.

A binary loss (BCE, BCE with Logits) reads a number label column as its
targets when every value is between 0 and 1 (0 / 1, or probabilities). Exactly
two other whole values (1 and 2, or -1 and +1) are its two classes, numbered 0
and 1 in number order; two texts (no / yes) are numbered in sorted order.
Anything else (a third value, or a value outside 0..1 that is not one of two
whole values) stops the run, naming the column and the values.
