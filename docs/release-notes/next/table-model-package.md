kind: added
area: deployment
page: user-guide/deployment/run-a-table-model-without-the-engine.md

**Score new rows without the Engine.** `cyxwiz-engine --export-package <graph> <folder>` writes a graph of data steps and a **Cox Model** as a folder that runs on any computer with Python: the steps, the fitted model and a small program, `predict.py`, that reads new rows from CSV or Parquet files and writes their risks. The steps learn from the Data Split's Train rows, or with `--fit all-rows` from every row but its test rows. The package can hold **SQL Query**, **Row Filter**, **Column Filter**, **Duplicate Remover**, **Missing Value**, **Sorter**, **Joiner**, **GroupBy** and **Math Formula** steps. Any other step before the Data Split is refused by its name, with every reason at once and nothing written. The packages of the test cases give the Engine's own answers to within 1e-6. It is a command for now: there is no menu entry.
