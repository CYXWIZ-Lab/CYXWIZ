kind: changed
area: training
page: user-guide/training/labels-and-targets.md

Compiling a graph now checks the labels against the model's outputs where it can see what trains, so the refusal shows on the Data Input before you press Train. A class label column of a table loaded in memory, with no step before the Data Split, is read once over every row with the run's own rules: a fraction, or more different values than the class outputs, is an error with the run's own message. An image folder with more classes than the class outputs (or other than two classes for BCE) and a regression loss on one label column with a last layer of more than one output are errors too. Before, the run refused these when it started or at its first batch. A table read from disk and data that steps change first are still checked when the run starts.
