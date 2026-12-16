kind: changed
area: training
page: user-guide/training/labels-and-targets.md

A table's or a sparse set's class labels are now read one way, decided once from the Train rows before the first batch, in memory and on disk alike. Whole-number labels that are not 0 to K-1 (for example 1, 2, 3 with three outputs, or -1 and +1) are numbered in number order and train; before, they were refused at the first batch. Text labels that are all whole numbers sort as numbers (`1`, `2`, `10`), as image and audio class names do; before, `10` came before `2`. The classes come from the Train rows only, so a class in Validation or Test no longer renumbers Train's classes. Runs that change: labels that were refused before now train, and text labels such as `1`, `2`, `10` get other class numbers: train them again.

New refusals, each naming the column, the value and its rows, at run start: a fractional class label (`1.9` trained as class 1 before), more different label values than the model's class outputs (a column of ids is refused before any per-class count is made), and a Validation or Test class the Train rows do not have.
