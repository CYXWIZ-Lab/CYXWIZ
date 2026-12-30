---
title: Run a table model without the Engine
description: Export a graph of data steps and the Cox, tree or blended models they fit as a folder, and score new rows with plain Python on a computer without CyxWiz.
type: how-to
area: deployment
audience: user
status: experimental
since: 1.0.8
owner: deployment
last_reviewed: 2026-12-30
related:
  - ../training/classic-cox-model.md
  - ../training/time-to-event.md
  - ../training/combine-predictions.md
  - ../evaluation/cross-validation-and-learning-curves.md
  - ../data-studio/publish-a-dataset.md
  - ../../concepts/data-pipeline.md
  - ../../concepts/steps-learn-from-train-rows.md
  - ../../reference/nodes/analytics/gradient-boosting.md
  - export-a-model.md
---

Use this when a graph prepares a table and fits a **Cox Model**, trees or a
blend of several models on it, and you want its answers for new rows on a
computer without CyxWiz: a server, a notebook service, a colleague's laptop.
The Engine writes one folder, the *package*. It holds the graph's steps, the
fitted models and a small Python program that runs them.

A graph that trains a network is exported another way: see
[Export a trained model](export-a-model.md).

## Before you start

- A saved graph with a **Data Split**, and before it one model step whose
  answer you want, or several whose answers a **Combine Predictions** node
  blends. These steps can stand between the Data Inputs and the Data Split:
  - tables: **SQL Query**, **Row Filter**, **Column Filter**, **Rename
    Columns**, **Duplicate Remover**, **Missing Value**, **Sorter**,
    **Joiner**, **GroupBy** and **Math Formula**;
  - scalers: **Standard Scaler**, **MinMax Scaler**, **Robust Scaler** and
    **Max-Abs Scaler**;
  - models: **Cox Model**, **Gradient Boosting** (all three objectives),
    **Decision Tree** and **Random Forest**;
  - **Combine Predictions**, by rank average or by mean.
- All of these steps in the graph itself: a package does not take a graph
  that has a subgraph or a **Preparation Recipe**, collapsed or expanded.
- The training files, where the graph finds them: CSV, TSV or Parquet. The
  export fits the steps again.
- On the other computer: Python 3.10 to 3.13.

## Write the package

1. Open a terminal in the folder that holds `examples`, or in your project's
   folder.
2. Run the Engine with `--export-package`, the graph and a new folder. No
   window opens. The example graph fits a Cox Model on 1,500 made-up rows:

   ```bash
   cyxwiz-engine --export-package examples/cyxgraph/time_to_event/time_to_event_cox_model.cyxgraph cox_package
   ```

   On Windows, add `2>&1 | Out-Host` in PowerShell. The Engine is a windowed
   program there: without it the terminal does not wait and shows nothing.
3. Read what it prints: the steps it took over, the rows the model was fitted
   on (*Fitted on the Train rows, 1050 of 1500.*), each model's score and the
   package's folder. The exit code is 0, or 1 when nothing was written.

| Option | What it does |
| --- | --- |
| `--fit train` | The steps learn from the Data Split's Train rows, as **Execute Pipeline** does. This is the default. |
| `--fit all-rows` | The steps learn from every row except the Data Split's test rows, as [Fit on all rows](../evaluation/cross-validation-and-learning-curves.md#train-on-all-rows) does after a cross-validation. |
| `--project <folder>` | The folder the file paths of the graph start from, and those of the graphs before it, when it is not each graph's own. |
| `--answer-columns a,b` | More columns new rows may come without. The columns the models learn (a target, a time, an event) are always such columns, unless another model reads one as a feature. When a step makes or renames one of them, name the columns it comes from. Only the Data Input a model's answer comes from may lack them: a column of the same name in another file is still needed. |
| `--stop-at-table` | The package begins at the files the graph's Data Inputs read, even when another graph wrote them: see [Start from the raw files](#start-from-the-raw-files). |

## Start from the raw files

One graph often prepares a table and writes it to a file, and another graph
fits the model on that file. The package then holds the steps of both, and
you give new rows as the raw files the first graph reads.

The Engine finds the first graph by itself. A run that writes a file with
**Export Parquet**, **Export CSV** or **Data Output** keeps
[a lineage file](../data-studio/publish-a-dataset.md#read-the-lineage) beside
it that names the graph. The export reads that for each Data Input's file,
then for the files the graph before reads, back to files no graph wrote.

The export runs each of those graphs again and compares its table with the
file: the same columns and the same rows, numbers to 12 digits. Keep the saved
graphs, the raw files and the files between the graphs where the runs left
them. None of them is changed.

The command prints the chain before it writes anything, each step of an
earlier graph with that graph's name:

```text
Steps:
  'Rows' (Data Input) of 'prepare.cyxgraph': 10 columns
  'Visits' (Data Input) of 'prepare.cyxgraph': 3 columns
  'Sums' (GroupBy) of 'prepare.cyxgraph': reads 'Visits'
  'Join them' (SQL Query) of 'prepare.cyxgraph': reads 'Rows', 'Sums'
  'Joined' (Data Input): reads 'joined.parquet', the table of 'Join them' of 'prepare.cyxgraph'
  'Cox Model' (Cox Model): reads 'Joined'
  'Split' (Data Split): left out, it divides the rows for the fit
```

This package asks for `Rows` and `Visits`. Add `--stop-at-table` to begin at
the file instead: new rows are then rows of `joined.parquet`.

What to know about such a chain:

- **An earlier step that learns has seen the test rows.** A scaler, a model or
  a **Missing Value** by mean in the first graph learned from every row it was
  given, the second graph's test rows too, so the score on those can be better
  than on new rows. The command and the package's `README.md` name each such
  step. Put the step in the graph with the **Data Split** to learn from the
  Train rows alone.
- **One raw file that two graphs read is given once**, when their Data Inputs
  have the same name and the same settings. Give Data Inputs that read
  different files different names.
- **The order of the rows can change.** The export compares the rows, not
  their places, and says so when the order is not the file's. A later step can
  depend on it: the row a **Duplicate Remover** keeps, a query with `rowid`,
  `first()` or `LIMIT`, or rows that are equal in a sort. End the first graph
  with a **Sorter**, or a query with `ORDER BY`, on columns that tell every two
  rows apart.
- **A query must give the same rows at each run.** A `LIMIT` without `ORDER BY`
  may not, and the export refuses a file it cannot make again.
- **A step that leaves rows out is named less often.** For a step of an
  earlier graph, `predict.py` says so only when no row is left.

## Score new rows

1. Copy the folder to the other computer and open a terminal in it.
2. Install the three Python packages it needs:

   ```bash
   python -m pip install -r requirements.txt
   ```

3. Run the program with a file of new rows for each Data Input, by the Data
   Input's name:

   ```bash
   python predict.py --input "Rows=new_rows.csv" --output predictions.csv --columns id,risk
   ```

   The files are CSV or Parquet. `--columns` picks the columns to write and
   their order; leave it out to write every column.
4. Read the last line, for example *225 rows read, 225 scored, 0 without a
   prediction*. When a step left rows out, a line before it says which step
   and how many. When the answer ranks the rows, a line says among how many,
   and another line names the steps that work over several rows at a time.

The package's `README.md` lists its Data Inputs, the columns each needs and
the exact command.

To try all of it, follow
[the example with two tables](../../../examples/cyxgraph/time_to_event/README.md#score-new-rows-without-the-engine):
a graph that joins units with their readings, files of new rows for both Data
Inputs, and what each command prints.

## What to expect

- **The same answers.** Numbers agree with the Engine's to 1e-6 on the same
  rows, and a class is the same class.
- **Nothing is learned from new rows.** A mean that **Missing Value** fills in
  is the training rows' mean, and a scaler scales by the training rows'
  values.
- **Steps over several rows see the new rows alone.** A **GroupBy** sums and a
  **Duplicate Remover** compares the rows of the new files, not the training
  rows. So does an **SQL Query** with a sum, a group or a window (`OVER`). The
  program names these steps: score all rows that belong together, such as the
  visits of one customer, in one file.
- **A rank depends on the rows beside it.** A **Combine Predictions** by rank
  average ranks each row among the new rows, so the same row gets another
  value in another file, and a row alone in its file gets 1. Score all rows
  you want to compare in one file. With **Rank inside each**, the rows of one
  group must be together. A blend by **mean** depends on the row alone.
- **Every row you give is scored.** When the graph's only Data Input has
  **Limit dataset rows** on, the model learns from those first rows, and the
  package still reads the whole file of new rows. A limit on a CSV or TSV file
  that is one of several, or that comes before another graph, is refused.
- **Times are read as UTC**, as the Engine reads them, whatever time zone the
  computer is set to. This matters for a time that has a zone, such as one an
  **SQL Query** makes with `to_timestamp`: its hour and its date are those in
  UTC.
- **Types come from the training file**, not from the new one. A code such as
  `007` stays text when the training file held text there. A whole number too
  large for the training file's type is read in a wider one. Whole numbers
  another program wrote as decimals (`5.0`, with NaN where there is none) are
  read as whole numbers again. When a column of whole numbers holds a real
  decimal such as `2.5`, or a decimal so large that it may not be exact, the
  column stays decimals and a line names it.
- **A missing value a Cox Model needs** gives no risk for that row, and so no
  blend of it: an empty cell in a CSV file, NaN or a missing value in a
  Parquet file. Trees answer such a row all the same, as they do in the
  Engine: a missing value goes right at every split.
- **An infinite value gives a Cox Model an infinite risk**, as in the Engine.
  A rank average places it first or last.
- **A step that keeps only rows with an answer** leaves out new rows, which
  have none yet. The program says so. Move that step out of the graph, or
  write its condition so that rows without an answer pass.
- **No network connection.** The program reads the files you name and writes
  one. It writes beside that file's place and moves it there when it is whole,
  so a full disk leaves an older file of that name as it was.

The same graph and the same training files give the same package, byte for
byte, when its queries return their rows in a fixed order: end an **SQL
Query** that joins tables with `ORDER BY`. The package holds the training
files' names and SHA-256 digests and the values the steps fitted, but none of
the rows.

## If something goes wrong

When the graph cannot be exported, the Engine lists every reason at once and
writes nothing. A step that is not in the list in
[Before you start](#before-you-start) is named with why a package cannot hold
it and what to do instead.

**cannot be exported: a package has no translation of it**: the rest of the
message says what to use for that step. Most often it is an **SQL Query** that
does the same. Where no query can, run the step in a graph of its own that
writes a file, read that file here, and export with `--stop-at-table`: new rows
then need the columns that step makes.

**cannot be exported: it reads the rows before each row**, or **it goes by the
places of the rows**: the step depends on the order of the rows. Write it as an
**SQL Query** with a window (`OVER`), or go by the values of a column.

**cannot be exported: it works out its answer from all the rows it is given
together**: a clustering or a t-SNE map would give new rows alone other
answers. Take the step off the path to the Data Split.

**cannot be exported: it applies a model from a file or another step**: a
package holds the models its own steps fit. Put the step that fits the model
in the predictor's place.

**takes its fitted values from another step**: a scaler or a **Missing
Value** in Transform Only mode has its **State** input linked. Set its
**Mode** to Fit + Transform.

**the graph trains a network**: use
[Export a trained model](export-a-model.md).

**the graph has a subgraph or a Preparation Recipe**: a package does not take
such a graph. Expanding the subgraph is not enough, since the graph is saved
with it all the same. Add its steps again outside it, and delete the
**Subgraph** node.

**leaves out the rows' Train, Validation and Test marks**: an **SQL Query**
selects its columns by name, and a step after it learns from the Train rows.
The message names that step. Add `__partition__` to the query's columns.

**joins two tables that each have Train, Validation and Test marks**: join
them in an **SQL Query** that selects `__partition__` from one of the tables.

**decides by `__partition__`**: a query, a condition or a join compares the
rows' Train, Validation and Test marks, for example to take the mean of the
Train rows. New rows are all marked as test rows, so the package would give
another answer than the Engine. Let a step that learns from the Train rows do
it (a **Missing Value**, a scaler), or write the value into the step. A query
may still select `__partition__`, group by it, or leave it out with `EXCLUDE`.

**has a NATURAL join**: such a join matches every column the two tables share,
and `__partition__` can be one of them. Write `JOIN ... USING (id)` or
`JOIN ... ON` with the key columns.

**uses EXCEPT or INTERSECT**: they compare whole rows, and `__partition__` can
be a part of those. The Engine keeps two rows apart that differ only in it, and
the package would not. Compare the key columns: `WHERE id NOT IN (SELECT id FROM
other)`, `WHERE EXISTS (...)`, or a join. `* EXCLUDE (...)`, which leaves out
columns, is no problem.

**takes columns by a pattern or a list with COLUMNS(...)**: `COLUMNS('_.*')` or
`COLUMNS(* EXCLUDE (id))` can take in `__partition__`. Name the columns.

**takes a column by its place, as in #1**: `#11` is the eleventh column, which
can be `__partition__`. Name the column.

**reads a query or a table that a text names**: the export does not read the
text in `query('...')` or `query_table('...')`. Write the query, or the table's
name, in the step itself.

**names a table's columns in a list after its alias**: in `FROM input AS
t(id, part)` or `WITH t(id, part) AS (...)` the list can give `__partition__`
another name, and the export cannot see what the query does with it. Name the
columns in the `SELECT`: `SELECT id, x AS size FROM input`. The list after
`VALUES` or after a function such as `range(5)` is no problem.

**which gives another answer at each run**: the step uses the current time or
a random number. Write the value into the step.

**learned from an infinite value, and its model file has no number**: trees
split a column between an infinite value and the next number, and the model
file cannot hold that split. Replace the infinite values of that column in the
training rows, or make them missing.

**rows at the start of its file (skip_rows)**: the Data Input's number of rows
to skip is no whole number, or is below 0. Correct it in the graph.

**reads only the first ... rows of its file**: a Data Input has **Limit
dataset rows** on, and its file is one of several or comes before another
graph. The package would read the whole file. Turn the limit off, or take the
rows you want with a **Row Filter** or an **SQL Query**.

**was changed after**, **was changed since** or **its steps give another table
now**: a graph before this one, a file it reads or the file it wrote is not the
one of its last run. Run that graph again, then export. Or add
`--stop-at-table` to begin at the file.

**that file holds the Coefficients output of**: an earlier graph wrote the
file from a step's second output, and a package follows the rows a step hands
on. Add `--stop-at-table`, and every file the graph reads is one you give. Or
copy that file alone to another name, without its `.lineage.json`, and read the
copy: the other files are still followed back.

**the graph that wrote 'joined.parquet' is not at**: the lineage file names a
graph that was moved or renamed. Put it back, or run it once from its new
place.

**was written by a graph that had not been saved**: save that graph and run it
again, so the lineage file can name it.

**learned from the Train rows of that graph's own Data Split**: a package
cannot tell which rows an earlier graph's Data Split chose. Take the Data Split
out of that graph and run it again, or move the step that learns to the graph
you export.

**is made from itself**: a graph reads the file and writes it again, directly
or through another graph. Write the result to a file of another name.

**two Data Inputs are named 'Rows'**: new rows are given by the Data Input's
name. Give each file's Data Input a name of its own, in every graph of the
chain.

**is there already: name a new or an empty folder**: the package never
replaces files.

**this package needs DuckDB**: another version is installed. Run the `pip`
command again, best in a virtual environment of its own. The package holds to
the version the Engine fitted with, because another version may order, round
or name something another way.

On a computer without a network, bring the packages along. On a computer
with a network:

```bash
python -m pip download -r requirements.txt -d wheels
```

Copy the `wheels` folder to the other computer and install from it there:

```bash
python -m pip install --no-index --find-links wheels -r requirements.txt
```

When the two computers differ in system or Python version, download for the
other one: `pip download` takes `--only-binary=:all:`, `--python-version` and
`--platform` (once for each kind of file the other system accepts) for that.

**PyArrow ... puts a filled value into another row**: the installed PyArrow
has a fault that would give wrong answers (version 21.0.0 on Windows has it).
Run the `pip` command again: `requirements.txt` names a version without it.

**has no column 'x1'**: the new file lacks a column the steps use. Columns the
steps do not know are ignored.

**holds 'unknown', and the training data held numbers there**: a cell of a
number column is text. Correct the cell, or leave it empty. For a column of
times the message names the training data's unit: *dates and times in whole
seconds* cannot hold `10:00:00.5`.

## Related

- [Fit a classic Cox model](../training/classic-cox-model.md)
- [Train a time-to-event model](../training/time-to-event.md)
- [Combine predictions](../training/combine-predictions.md)
- [Cross-validate a graph](../evaluation/cross-validation-and-learning-curves.md)
- [Write the prepared dataset](../data-studio/publish-a-dataset.md)
- [The data pipeline](../../concepts/data-pipeline.md)
- [Steps learn from the Train rows](../../concepts/steps-learn-from-train-rows.md)
- [Gradient Boosting node](../../reference/nodes/analytics/gradient-boosting.md)
- [Export a trained model](export-a-model.md)
