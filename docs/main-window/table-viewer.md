---
title: Table Viewer
description: The window that shows a table to sort, filter, format, edit, plot or export, and the table grid it shares with SQL views.
type: reference
area: data-studio
audience: user
status: stable
since: 1.0.7
owner: data-studio
last_reviewed: 2026-12-16
related:
  - ../user-guide/data-studio/query.md
  - ../user-guide/data-studio/sql-workbench.md
  - ../user-guide/data-studio/profile.md
redirect_from:
  - ../usage/table_viewer.md
---

The **Table Viewer** shows a table held in memory, to sort, filter, format,
edit, plot or export. Its grid is also the results grid of the
[SQL Workbench](../user-guide/data-studio/sql-workbench.md) (Results), an
SQL step's **Output preview** in Properties and Data Studio's
[Query tab](../user-guide/data-studio/query.md), so a table looks and
behaves the same in all four.

## Where tables come from

| From | What opens |
| --- | --- |
| **Open dataset** (or **Open a loaded dataset...** when nothing is open) | The first rows of a dataset a Data Input loaded (10,000 by default); the dataset itself stays where its Data Input put it. |
| The **Asset Browser**: double-click a table file, or right-click it and select **Open in Table Viewer** | A file a Data Input loaded opens as that dataset. Any other opens its first 200,000 rows, read from the file in a task (**Background Tasks** and the viewer show it; Cancel takes effect once the file is read, before its rows are converted), and nothing is registered. Files over 1 GB are refused with a note; a Data Input reads them from disk. |
| **Open in Table Viewer** in Data Studio's Query tab, the SQL Workbench and an SQL step's Properties (input, output preview, checks) | The table. An output larger than 200,000 rows opens its first 200,000 and says so in the tab name. |
| **View data** on a Python value in the Variable Explorer | The value. The tab shows where it comes from, **Read again**, and for arrays with more than two axes which slice is shown (Up / Down step the first index). A value read with a row limit says *Showing the first N of M rows. Sorting and stats use these rows.*; **Read all rows** reads it again with no limit. The read runs on the Python worker and is listed in Background Tasks as *Read <name> from Python*; **Save as CSV** is listed as *Save <name> as CSV*. A Python call cannot be stopped part way, so neither has Cancel. |
| A notebook or script that shows a table | The table. |

Each table opens in its own tab and comes to the front. Opening the same
in-memory table again (a step's output after a rerun) refreshes its tab.
Each table keeps its own column widths.

A dataset or a result is read in the background, so the Engine keeps
working while a large one opens: under the toolbar the viewer shows
*Opening <name>* with how far it is (*40,000 of 100,000 rows*) and
**Cancel**, and the same task is in **Background Tasks** (*Open <name> in
the Table Viewer*). The tab opens when the rows are read; a read that fails
or is cancelled says so in the status bar. MNIST's test set (10,000 rows,
785 columns) opens in about 3 seconds.

## The grid

- **One line per cell.** Line breaks and tabs show as spaces; a value
  longer than 300 characters shows its start. Hover a cut-off cell for its
  whole value. Text columns open at most 420 px wide; drag a column edge to
  widen.
- **Empty cells** show a faint `null`.
- **Numbers** show in their shortest exact form (`106.4`); a long one shows
  10 significant digits (`0.6666666667`). Decimal columns from SQL are
  numbers. Dates show as `2024-01-02`.
- The header icon says the column's kind: `#` number, `A` text.
- **Sort**: click a header (ascending, descending, then the table's own
  order). The row numbers stay frozen at the left while you scroll right.
  Empty number cells sort last either way; equal values keep their order.
- **Large tables work in the background.** Sorting, Hide and Find's count
  read every row. Up to 200,000 cells this happens at once; past that it is
  a task (in Background Tasks as *Sorting by <column> in <table>*,
  *Filtering for "<text>" in <table>* or *Finding "<text>" in <table>*).
  The grid keeps its rows while the task runs. A line over the grid shows
  its progress, and **Cancel** keeps the rows and the header's arrow as
  they were. A new sort or filter replaces a running one. Cells cannot be
  edited while a task reads the table. On MNIST (10,000 x 785), Hide on
  `255` takes 0.2 s, and Find's count (605,944 cells in 10,000 rows for
  `25`) about 0.5 s.
- **Wide tables**: the grid shows up to 500 columns at a time. A table with
  more (MNIST has 785) shows the column pager under the grid, *Columns:
  1 - 500 of 785* with previous and next; the frozen columns (Lock) stay in
  every block, and the rows keep their sort and filter.
- **Select**: click a cell; Ctrl+click adds a cell, Shift+click a range.
- **Right-click a header**: sort, clear the filter, colour map (Viridis,
  Inferno, RdYlGn, Blues, Plasma), number formats (decimals, thousands
  separator, percentage, prefix / suffix, currency), **Plot** (Table Viewer
  only), copy the column.
- **Right-click a cell**: copy the cell, the row or the selection; select
  the row or the column; **Filter by This Value**; **View Column
  Statistics** (Table Viewer only).

In the Workbench, the preview and the Query tab the grid is read-only and
shows no data bars; it shows up to 500 rows (Workbench), 5 rows (preview)
or the query's rows (Query).

## Toolbar

| Control | What it does |
| --- | --- |
| Open dataset | Another loaded dataset, in a new tab. Click it in the list (each shows its rows, columns and where it is held), set **Rows to open** (1 to 1,000,000; 10,000 at first), then press **Open**, or double-click it. Only those first rows are read; the dataset stays where its Data Input loaded it. **Cancel** closes the list. |
| Stats | The Stats sidebar: the selected column's rows, missing, distinct, empty texts; numbers add min, max, mean, std, quartiles and a histogram (**Plot** opens it in the Plot window); text adds its most common values. Computed in the background (in Background Tasks as *Profile <name>*), again after an edit. It is the same profile as Data Studio's [Profile tab](../user-guide/data-studio/profile.md): a tab showing a whole loaded dataset, unedited, is profiled exactly as Data Studio profiles it, and the answers either one saved serve the other (MNIST: 62 s the first time, 1.3 s for the other). A tab with part of a dataset, a result or an edited table is profiled on its own rows. |
| Data Bars | A bar in each number cell, its length the value within the column's range. |
| Line # | The row-number column. |
| Rows per page | 10 to 1,000 (100). Past one page the pager is under the grid: first, previous, page, next, last, and which rows are shown. |
| Filter (funnel) | Type and press Enter: matching cells are highlighted. Not case sensitive, any part of a cell (Find sets both). While a filter is set, **x** (*Clear filter*) beside **Hide** clears it. |
| Hide | Only the rows with a matching cell; sorting keeps them. No match shows "No row contains ..." under the grid. |
| Lock | How many data columns stay frozen at the left. |
| Find | A window over the same filter (its text is the toolbar's): **Case sensitive**, **Whole cell**, how many cells in how many rows match, **Clear**. The count is worked out only while Find is open. |
| Save | Writes an edited table back to its file (CSV, TSV / TXT, HDF5); Ctrl+S. Not for a Python value: export it instead. |
| Export | **CSV**, **TSV**, **JSON** or **Parquet** to a file you pick, or **Copy as CSV**. **Only the shown rows** writes the grid's rows in its order (sorted, filtered); **Column names first** applies to CSV and TSV. The writing is a task (*Export <table> to <file>*, *Copy <table> as CSV*); the status bar says when it is done and what was written. |
| X | Closes the tab. |

### Column names in JSON

JSON uses one key per column. The first occurrence of each name keeps it.
An empty header gets a name based on its position, such as `column 1`.
If a name repeats or a generated name is taken, the exporter adds the first
available suffix starting at ` (2)`. It reserves all original names first,
so `price`, `price`, `price (2)` become `price`, `price (3)`, `price (2)`.
The table and its CSV and TSV headers stay unchanged.

## Status bar

The line under the grid shows, for the tab in front:

- the table's size, *n rows x m cols*;
- the selected cell, *Cell: Row r, Col c*, or *No cell selected*;
- a memory estimate, in KB or MB, counted as 8 bytes per cell;
- the last message, for example what an export wrote or why an open failed
  (in the error colour when it failed).

A tab whose table could not be read shows *Failed to load table* instead.

## Editing cells

Double-click a cell, type, and press Enter (Escape cancels; a click
elsewhere keeps the edit). The tab gets a `*` until saved; the column's
kind, data bars and Stats follow the edit.

The viewer treats an edit as a number only when the whole entry is numeric.
For example, `2.5e3` is a number and `12kg` stays text. Clearing a cell
leaves it empty. When you edit a cell or open a CSV or delimited text file,
integers outside the signed 64-bit range stay as text to preserve their digits.

A tab whose dataset was removed or loaded again with new data stays open as
a frozen copy of the rows it shows, with a line saying so (see
[Loaded data](../concepts/loaded-data.md#when-data-is-released)).

## Example

In Data Studio's Query tab:

```sql
SELECT i, 'Row ' || i AS label, DATE '2024-01-01' + CAST(i AS INTEGER) AS day, i * 0.5 AS half
FROM range(1, 8) t(i)
```

Select **Open in Table Viewer**, then **Export > CSV...**. The file holds:

```text
i,label,day,half
1,Row 1,2024-01-02,0.5
2,Row 2,2024-01-03,1
...
7,Row 7,2024-01-08,3.5
```

**Find** `row 3` matches 1 cell in 1 row; with **Case sensitive** on it
matches none.

## Related

- [Explore with SQL in the Query tab](../user-guide/data-studio/query.md)
- [Write SQL steps in the SQL Workbench](../user-guide/data-studio/sql-workbench.md)
- [Profile a dataset](../user-guide/data-studio/profile.md)
- [Loaded data](../concepts/loaded-data.md)
