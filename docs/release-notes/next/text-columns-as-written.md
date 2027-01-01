kind: fixed
area: data
page: main-window/data-input-dialog.md

**A column you give the type Text, Picture or Sound is read from a CSV or TSV file as it is written.** A text that is the word `nan`, `NA` or `null` stays a text, and `007` keeps its zeros, where such a cell was taken for a missing value and a column of digits for numbers. Only an empty cell is missing there, and the missing values you name on the Data Input. A column whose type you did not choose is read as before.
