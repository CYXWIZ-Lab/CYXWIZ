kind: added
area: graph-editor
page: main-window/data-input-dialog.md

**The Data Input shows every column of your data, with its type and what it is used for.**

- The new **Columns** tab has a row for each column: a few of its values, its type of data (numbers, category, text, number list, picture, sound, or one a plugin adds), the reason for the type, and the pin of the Data Loader that gives it. It works before **Apply**, from the start of the file.
- Change a type by hand: only the types that can read the values can be chosen, and the others say why not. The Data Loader's pins follow it.
- The label, the event, and the roles group, weight, ID and ignore are chosen there, and so are the columns to leave in the file. They are the settings the node had, and Data Studio's Profile shows the same roles. The **Rows and columns** tab is gone: the rows to skip and the row limit are on **Source**.
- One Undo takes an **Apply** back, and an **Apply** without a change writes nothing.

Graphs saved before open with their label and roles, and train as before.

Fixed on the way: a Parquet, Feather, Arrow or JSON Lines file of which only some columns were read got all of them back when Train loaded it again; the label of a file without a header row was dropped on Apply (its columns are now `f0`, `f1`, ... in Preview too, the names the load gives them); the message for an empty choice of columns named a tab that did not exist; and opening Data Studio's Profile put the project's column roles in place of the graph's, so a graph from another computer could lose its own. Profile now shows the graph's.

- Undo of an **Apply** that had read the data in another way (without a column, or with other settings of the file) left the newer data in place: the node is now *Not loaded*, and Apply or Train reads it as the graph says.
- A Feather or Arrow file applied again with other settings, such as other columns to read, kept the table loaded before.
- A table used as **Text** kept its old label when another one was chosen on Source.
- A column without a name, such as the index pandas writes, was trained on in a graph without a label although its role kept it out.
- **Skip first rows** and **Limit rows** are dimmed for a file they do not change: only a CSV or TSV file can be read in part.
