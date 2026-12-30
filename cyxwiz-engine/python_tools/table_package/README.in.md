# {{graph}}: score new rows

This folder scores new rows with what the CyxWiz graph `{{graph}}` fitted: its
steps and its models. It needs Python 3.10 to 3.13 and the three packages in
`requirements.txt`. It does not need CyxWiz, and it opens no network
connection.

## Run it

```bash
python -m pip install -r requirements.txt
{{command}}
```

- `--input "Name=file"`: new rows for one input, a CSV or a Parquet file. Give
  it once for each input below.
- `--output`: the file to write, `.csv` or `.parquet`.
- `--columns "a,{{prediction}}"`: the columns to write, by name and in this
  order. Leave it out to write all of them.

The answer is the column `{{prediction}}`. A row can come without one: a Cox
Model gives none where a value it needs is missing, while trees answer all the
same. It is then an empty cell in a CSV file, and no number (missing or NaN) in
a Parquet file. The command prints how many rows it read, how many it scored
and how many rows a step left out.{{ranks}}

## The inputs

{{inputs}}
Other columns are ignored. Text in a number column is refused, with the column
and the value.

## What it does

It was fitted on {{fit}}. The steps, in order:

{{steps}}

What the fit reported:

{{outcomes}}

New rows are never learned from: a value a step fitted (a mean, a coefficient,
a tree) is the one of the training rows. A step that sums, sorts, ranks or
removes duplicate rows does so among the new rows alone.

## The files

- `plan.json`: the steps, with the query each one ran and the columns it gave.
- `model/`: the fitted models, and the values the scalers fitted.
- `predict.py`, `prepare.py`: the programs, under the Apache License 2.0
  (`LICENSE`).
- `requirements.txt`: the versions the results were compared with CyxWiz on.
  The programs refuse another version of DuckDB than {{duckdb}}.
