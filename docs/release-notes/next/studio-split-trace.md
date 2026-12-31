kind: fixed
area: training
page: user-guide/training/studio-debugger.md

Local Debug now uses the selected compute device on its worker thread,
fixing a crash when starting a CPU debug run before training. For in-memory
Arrow tables, Data Split shows the selected row's partition and the full
training, validation and test counts.
