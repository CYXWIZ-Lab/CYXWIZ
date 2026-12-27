---
title: Run a table model without the Engine
description: Export a graph of data steps and a Cox Model as a folder, and score new rows with plain Python on a computer without CyxWiz.
type: how-to
area: deployment
audience: user
status: experimental
since: 1.0.8
owner: deployment
last_reviewed: 2026-12-27
related:
  - ../training/classic-cox-model.md
  - ../evaluation/cross-validation-and-learning-curves.md
  - ../../concepts/steps-learn-from-train-rows.md
  - export-a-model.md
---

Use this when a graph prepares a table and fits a **Cox Model** on it, and
you want its risks for new rows on a computer without CyxWiz: a server, a
notebook service, a colleague's laptop. The Engine writes one folder, the
*package*. It holds the graph's steps, the fitted model and a small Python
program that runs them.

A graph that trains a network is exported another way: see
[Export a trained model](export-a-model.md).

## Before you start

- A saved graph with a **Data Split**, and one **Cox Model** before it. These
  steps can stand between the Data Inputs and the Data Split:
  **SQL Query**, **Row Filter**, **Column Filter**, **Duplicate Remover**,
  **Missing Value**, **Sorter**, **Joiner**, **GroupBy**, **Math Formula** and
  **Cox Model**.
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
   on (*Fitted on the Train rows, 1050 of 1500.*), the Cox Model's C-index and
   the package's folder. The exit code is 0, or 1 when nothing was written.

| Option | What it does |
| --- | --- |
| `--fit train` | The steps learn from the Data Split's Train rows, as **Execute Pipeline** does. This is the default. |
| `--fit all-rows` | The steps learn from every row except the Data Split's test rows, as [Fit on all rows](../evaluation/cross-validation-and-learning-curves.md#train-on-all-rows) does after a cross-validation. |
| `--project <folder>` | The folder the graph's file paths start from, when it is not the graph's own. |
| `--answer-columns a,b` | More columns new rows may come without. The Cox Model's time and event are always such columns. Name the ones a step makes them from. |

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
   and how many.

The package's `README.md` lists its Data Inputs, the columns each needs and
the exact command.

## What to expect

- **The same answers.** The risks agree with the Engine's to 1e-6 on the same
  rows.
- **Nothing is learned from new rows.** A mean that **Missing Value** fills in
  is the training rows' mean.
- **Steps over several rows see the new rows alone.** A **GroupBy** sums and a
  **Duplicate Remover** compares the rows of the new files, not the training
  rows.
- **Types come from the training file**, not from the new one. A code such as
  `007` stays text when the training file held text there. A whole number too
  large for the training file's type is read in a wider one.
- **A missing value the model needs** gives no risk for that row: an empty
  cell in a CSV file, NaN in a Parquet file.
- **A step that keeps only rows with an answer** leaves out new rows, which
  have none yet. The program says so. Move that step out of the graph, or
  write its condition so that rows without an answer pass.
- **No network connection.** The program reads the files you name and writes
  one.

The same graph and the same training files give the same package, byte for
byte, when its queries return their rows in a fixed order: end an **SQL
Query** that joins tables with `ORDER BY`. The package holds the training
files' names and SHA-256 digests and the values the steps fitted, but none of
the rows.

## If something goes wrong

When the graph cannot be exported, the Engine lists every reason at once and
writes nothing.

**cannot be exported: a package has no translation of this step yet**: the
step is not in the list in [Before you start](#before-you-start). Replace it
with an **SQL Query**, or run it in a graph of its own that writes a file and
read that file here.

**the graph trains a network**: use
[Export a trained model](export-a-model.md).

**leaves out the rows' Train, Validation and Test marks**: an **SQL Query**
selects its columns by name. Add `__partition__` to them.

**joins two tables that each have Train, Validation and Test marks**: join
them in an **SQL Query** that selects `__partition__` from one of the tables.

**which gives another answer at each run**: the step uses the current time or
a random number. Write the value into the step.

**is there already: name a new or an empty folder**: the package never
replaces files.

**this package needs DuckDB**: another version is installed. Run the `pip`
command again, best in a virtual environment of its own.

**has no column 'x1'**: the new file lacks a column the steps use. Columns the
steps do not know are ignored.

**holds 'unknown', and the training data held numbers there**: a cell of a
number column is text. Correct the cell, or leave it empty.

## Related

- [Fit a classic Cox model](../training/classic-cox-model.md)
- [Cross-validate a graph](../evaluation/cross-validation-and-learning-curves.md)
- [Steps learn from the Train rows](../../concepts/steps-learn-from-train-rows.md)
- [Export a trained model](export-a-model.md)
