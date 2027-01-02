kind: added
area: training
page: user-guide/training/speech-data.md

**Data Input: a table of recordings and the text spoken in them.**

- A table file (CSV, TSV or pipe-separated) whose cells name recordings is a table like any other: each column has its type of data (**Sound**, **Text**, **Category**, **Number list**), its use and its pin. There is no use of its own for it on the Source tab.
- On **Columns**, the selected column has the settings of its type: the **Sample rate** of a Sound column and what the graph makes of it, with **Show on canvas** or **Add a Mel Spectrogram**; **Lower case** for a Text column; what the numbers of a Number list are **Counted in**.
- When a table has such a Sound or counted Number list column in use, Apply reads every row and opens every recording in the background, with **Stop**. The strip says how many rows can be used, and each column what was found in it, with the first row that fails on hover. A line says when a setting differs from the one the rows were read with. Other tables are not read for it.
- When the first line of a CSV or TSV file does not fit the delimiter, the header or the quotes (LJSpeech's `metadata.csv` has pipes, no header and quotes that are text), a line says so, and **Use these settings** sets those that do. Nothing changes until you select it.
- A graph saved when such a file had a use of its own opens as a table with the columns and settings it was saved with; **Apply** saves it so. Rows without a text or a speaker are refused then, where they were left out before, and a run that was stopped starts again.
