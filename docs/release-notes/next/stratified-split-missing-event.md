kind: fixed
area: training
page: user-guide/training/classic-cox-model.md

**A missing event no longer stops a stratified split.** With Stratified on, a Data Split in a time-to-event graph (a Cox Loss, or a graph that trains nothing whose Data Split's rows come through a Cox Model) keeps each part's share of events, and rows with no event value are now a group of their own, as in cross-validation's folds. A Row Filter (*event IS NOT EMPTY*) or a Missing Value step after the Data Input can then drop or fill those rows. Before, the split could not be made: the data steps learned from every row (a Cox Model fitted the Validation and Test rows too, with a warning only in the log), and cross-validation refused the graph with a message that named no column. A split that still cannot be made, a class label with an empty cell say, now names the column.
