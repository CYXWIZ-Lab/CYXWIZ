---
title: Data Input dialog
description: "The Data Input node's dialog, tab by tab: the source and how its rows are used, the data strip, Preview, Profile, Memory and Audit."
type: reference
area: graph-editor
audience: user
status: stable
since: 1.0.7
owner: graph-editor
last_reviewed: 2026-12-30
related:
  - node-dialogs.md
  - data-input-formats.md
  - ../user-guide/data-studio/bring-in-data.md
  - ../user-guide/data-studio/download-a-dataset.md
  - ../concepts/loaded-data.md
redirect_from: []
---

**Data Input** is the one way data enters a graph. It reads a file or a
folder: a table (CSV, TSV, JSON Lines, Parquet, Feather, Arrow / IPC, a ZIP
of text documents, a dataset in an HDF5 file), text, one long text file cut
into documents, a token-tagging table, a time series, recordings with their
text (paired speech), a folder of images or a folder of audio. Databases come in
through Data Studio's [SQL Workbench](../user-guide/data-studio/sql-workbench.md),
not through Data Input. Open the dialog by double-clicking the node; the
buttons every dialog shares are in [Node dialogs](node-dialogs.md).

How each kind of source is read (table options, plugin formats, HDF5,
text, images and audio) is in [Data Input formats](data-input-formats.md).

## The tabs

| Tab | What it holds |
| --- | --- |
| **Source** | The file or folder and how its rows are used (next section) |
| **Preview** | The first rows; for an image folder, its first 24 images with their class once it is loaded (Data Studio's **Explore > Images** shows them all) |
| **Profile** | The loaded data's profile; for an image folder, the image profile (counts, classes, sizes, prepared sets; see [Profile](../user-guide/data-studio/profile.md)) |
| **Rows and columns** | Which columns load, the rows to skip and the row limit. Not shown for an image or audio folder, which has no rows to read. |
| **Memory** | How the data is held, and unloading it |
| **Audit** | A check of the loaded dataset |

### Check a text dataset's class counts

If the loaded table is replaced while you browse, Preview discards the old
pages and refreshes from the first page. This also refreshes label counts,
even when the new table has the same column names.

Choose a label column with a unique header, then open **Preview > Class
distribution**. Before **Apply**, the CSV or TSV preview counts only the
first rows of the file. After **Apply**, the loaded text preview counts
the full label column, including rows beyond the current page.

The source sample shows empty cells as `(empty)`. The loaded dataset shows
nulls as `<null>`. If a label already uses that name, the preview adds
` (2)` to the missing group, then ` (3)` and so on until the name is free.
The original labels keep their names and counts. If two headers match
the selected label column, rename one before reading the distribution.

## Source: the file or folder, then how its rows are used

**1. Source** begins with where the data is:

| Choice | What it is |
| --- | --- |
| **This computer** | A file or folder, described in this section |
| **CyxCloud** | A file of a dataset in your account; see [Train from a CyxCloud dataset](../distributed-training/cloud-datasets.md) |
| **Kaggle**, **Hugging Face** | Files that the dialog downloads into the project; see [the next section](#kaggle-and-hugging-face) |

**This computer** has one field, **File or folder**, with **Browse file...**
and **Browse folder...**. Under it, **Detected** says what it is:

- a file: its format and columns (*CSV table, 30.0 MB, 3 columns:
  (unnamed), statement, status*), with **Format options** (format,
  delimiter, header row, decimal separator, quote character, missing
  values; a ZIP's member list). Change the format only when the extension
  is wrong.
- a text file: a `.txt`, a file of plain UTF-8 text whose name has no known
  extension (such as `enwik8`), or a ZIP holding one file (*Text file, in a
  ZIP, 34.8 MB, enwik8*). Its **Format options** are the file in the ZIP
  and what to do with bytes that are not UTF-8; in place of **2. Use the
  rows as** it has **2. Cut the text into rows**. See
  [A text file cut into documents](data-input-formats.md#a-text-file-cut-into-documents).
- a folder: what its files are (*Image folder: flat folder, 25,000
  images*, or *2 class folders (cat, dog)*), with **Scan again**.

**2. Use the rows as** offers only the uses that fit the source:

| Use | For | Columns |
| --- | --- | --- |
| **Table** | A table file | A label column; every other column is an input feature |
| **Text** | A table file or a folder of text files | A text column and a label column |
| **Token tagging** | A table file | Token, tag, POS and sentence columns |
| **Time series** | A table file | A label column and a **Time column** |
| **Paired speech** | A table file of recordings and their text | Audio, text, speaker, group and durations columns |
| Images | A folder of images | **Labels from**: class folders, or a flat folder and a labels CSV |
| Audio | A folder of audio | Labels, sample rate, length |

For a time series, the rows are put in the **Time column**'s order on
load (missing times last), so windows and a chronological split follow
time. A column named date, time, timestamp, datetime or ds is offered with
**Use it**; with none, the rows keep the file's order. The strip then
reads *as sales (time series by date)*. A table kept on disk cannot be put
in order, and the load says so.

Training, validation and test roles come from the graph's Data Split, not
from this node. The label column is the one you pick: **(none)** means the
table has no label, and nothing takes a column by its name for you. How
training reads it, and when it refuses it, is in [How training reads the
label](../user-guide/training/labels-and-targets.md).

### Kaggle and Hugging Face

These two choices list a dataset's files and download the ones you tick into
the project's datasets folder. Then the dialog goes back to **This computer**
with the first of them. The steps are in [Download a dataset from Kaggle or
Hugging Face](../user-guide/data-studio/download-a-dataset.md). They need an
open project.

| Control | What it does |
| --- | --- |
| **Web address or name** | The dataset's page, or its short name. Only the name in it is used. Each provider keeps its own text |
| **Read as** | What the text names, or why it names nothing |
| **Token** | Whether your token for the provider is saved, with a link to **Preferences > Data sources**. A public dataset needs none |
| **Show files** | Asks the provider for the file list; **Stop** ends it |
| The file table | A box for each file, its size, and what the Data Input reads it as. The box in the heading ticks every file whose name says that it is data; a README, a licence and a file of unknown type are ticked by hand |
| **Read the rules** | Opens the dataset's page, or the competition's rules, in your browser |
| **Change address** | Goes back to the address. What a cancelled download left of a file is deleted, also from an earlier session, unless another Data Input keeps it |
| **Download** | Downloads the ticked files. Over your size limit it asks first |
| **Cancel download** | Stops it, and keeps what has arrived for the next time, unless the provider gives no version of the file to go on from |
| **Use the downloaded files** | Shown when a download ended while the node had got another source. Takes the files in place of that source |

While one of these is chosen, **Apply** is off: there is nothing to load
before the files are here. Looking at the other provider deletes nothing: the
list and the ticks are there when you come back. A download goes on when the
dialog is closed. Opened again, the dialog shows where it stands and takes
the files that are finished: the first for itself, each other one in a new
Data Input. A new Data Input opens on the provider you used last; choosing
**This computer** or **CyxCloud** yourself ends that.

**Apply** and **OK** with a source on this computer decide the source: what a
cancelled download left of a file is deleted then, unless another Data Input
keeps it to go on from, and finished files stay in the project. The hover of both buttons says so when there is something to
decide.

A file whose type is not known gets no Data Input of its own; the dialog
names it. Ticked alone, it becomes this dialog's source.

A source that was downloaded shows **From** under **Detected**: the dataset,
its version and the day. **Download again** gets the same files once more,
downloads only what is missing or changed, goes on from what a cancelled
download left, and keeps the choices in the dialog. The graph keeps the
dataset, the version and the file, never a token. They do not count as a
change of the graph when a run is resumed. Another data file does.

### Sequence columns for token tagging

With **Token tagging**, the Source tab shows **Sequence columns**. The file
has one row per sentence, and each column holds space-separated values, one
per token.

| Field | What it sets |
| --- | --- |
| **Token column** | Required. The words; word ids come from it. |
| **POS column (optional)** | Part-of-speech ids, for a POS Embedding on a Concatenate's Input 2. Without it, a word + POS Concatenate does not compile. |
| **Tag column** | Required. The per-token labels (BIO tags). It replaces the label column. |
| **Sentence id column (optional)** | Groups rows into sentences; without it each row is one sentence. |
| **Max sequence length** | Longer sentences are cut; `0` uses the longest in the data. |

The padding that fills a sentence up to the batch's longest is always
masked: the layers that read along the sentence, the loss and the metrics
count each sentence's real tokens only.

When the file has columns with the usual names (`tokens`, `pos_tags`,
`ner_tags`, `sentence_id` and similar) that differ from the chosen ones, a
*Suggestion:* line names them; **Use** fills them in. A column that is not
in the file is marked in red. The vocabularies for words, POS and tags are
built from the data when training reads it.

### Paired speech

With **Paired speech**, each row of the table file is a recording and the
text spoken in it. The Source tab shows, in order: **Reading the file**
(**Delimiter**: **From the file**, **Comma**, **Tab**, **Semicolon**,
**Pipe**; **First row is the header**; quotes), **Columns** (**Audio**,
**Text**, **Speaker**, **Group**, each a picker of the file's own
columns), **Durations** (**Align in the Engine** or **From a column**, which
shows **Counted in**: **This Mel's frames**, **Other frames**, **Seconds** or
**Milliseconds**),
**Text into tokens** (**Characters**, **Lower case**, **Vocabulary**),
**Mel targets** with **Sample rate**, and after Apply **Checked**,
**Speakers**, **Output pins** and, with a Data Split after the input,
**Parts**. **First rows** ends it, and with durations from a column a second
table shows them as the model reads them. **Output pins** lists the four pins the
set gives on the Data Loader after the input, with their types: *text · Int64
[batch, tokens] + lengths*, *speaker · Int64 [batch]*, *audio · Float32
[batch, frames, bins] + lengths, from the Mel node after it*, *durations · Int32 [batch, tokens]*
nothing in Align mode (greyed: a Monotonic Alignment node in the graph finds
the durations while training) or from the column; before Apply it follows
**Mel targets**. Its last line names
that Data Loader, or says that none is linked yet. A file shaped as
LJSpeech's `metadata.csv` gets a line naming it and **Use these
settings**. While Apply reads the rows, **Stop** ends it. Every field's
hover gives its meaning. A graph on the node's pins compiles, trains and
runs Run Test. See [Load recordings with their
text](../user-guide/training/speech-data.md).

### Class names of an image folder

Once an image folder is loaded, its Source tab has **Class names**: a row
per class (its label in the CSV, or its folder) with a name to type and a
**suggested** one, the file-name prefix every file of the class shares
(*cat* for `cat.1.jpg`, *dog* for `dog.1.jpg`) when each class has its own.
**Use suggested** fills them in. Apply saves them with the node (an empty
name keeps the label), and every screen and the index's `label_name` use
them at once, without loading the images again. Class indices do not
change. They follow the labels, sorted numerically for numbers.

For image and audio classification with a class-index loss, each batch
carries one Int32 class ID per example. The target tensor owns those IDs
even after the batcher starts preparing the next batch.

## The data strip

Above the tabs a strip says what the node loads and how far it got, on
every tab:

- the file or folder;
- its state: *Not loaded*, *Loading: ...* with the seconds so far, *Loaded
  in 1.79 s as sentiment_mental_health (text)*, or a red *Not loaded* with
  the reason and what to do;
- the counts (*52,681 samples, 7 classes, 30.0 MB on disk*);
- how the data is held: *30.4 MB in memory*, *kept on disk (Parquet
  ...)*, or *decoded once at the Resize size into cache/images when
  training starts*.

When an Apply fails while an earlier load stays, the strip keeps the
earlier load and says the last Apply failed.

**Apply** and **OK** reuse the loaded data when neither a setting nor the
source changed. They read the source again when the file was written since
it was loaded, or a file was added to, removed from or renamed in the
folder or one of its class folders. For recordings, a file written again in
place counts too. For images and text folders it does not: change a setting,
or use **Unload from memory** first.

## Rows and columns

- **Include all columns**, or pick the columns to load.
- **Skip first N source rows:**.
- **Limit dataset rows**: Apply loads at most that many rows; only those
  are split and trained on.

To keep only some rows by value, filter them in Data Studio's Prepare job
or with a [Row Filter](row-filter-dialog.md) or SQL Query node.

## Memory and Audit

- **Memory** shows **Current Status:** (*In Memory*, *On disk (Parquet)*,
  *Lazy-loaded*, *On Disk (streaming)* or *Not Loaded*), the rows, a
  table's columns, and **Unload from memory**. For a table, **Force
  disk-backed cache** under **Advanced** keeps even a small one on disk
  instead of in memory. See [Loaded data](../concepts/loaded-data.md) and
  [Data bigger than memory](../concepts/data-bigger-than-memory.md).
- **Audit** (**Dataset audit**) checks the loaded dataset: *Failed*,
  *Warnings* or *Passed*, with the dataset name, rows, columns, what read
  it, and a table of errors and warnings. Before a load it says "Click
  Apply to load data and run the audit."

## Related

- [Data Input formats](data-input-formats.md)
- [Node dialogs](node-dialogs.md)
- [Bring data into Data Studio](../user-guide/data-studio/bring-in-data.md)
- [Download a dataset from Kaggle or Hugging Face](../user-guide/data-studio/download-a-dataset.md)
- [Loaded data](../concepts/loaded-data.md)
