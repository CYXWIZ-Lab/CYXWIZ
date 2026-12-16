kind: fixed
area: graph-editor
page: main-window/row-filter-dialog.md

Row Filter now treats NaN as missing in numeric comparisons. To include missing rows, add an explicit *is empty* condition with *or*. Numeric equality on in-memory Arrow tables reads column values directly. The dialog flags hexadecimal numbers before saving.
