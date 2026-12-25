kind: changed
area: training
page: user-guide/training/time-to-event.md

**The Data Split's Stratified keeps the event share in a time-to-event graph.** With a Cox Loss, Stratified now gives Train, Validation and Test the table's share of events (1) and censored rows (0), as cross-validation's folds do. Before, it grouped the rows by bins of the time. The same seed therefore puts different rows in each part than before: a time-to-event run trained with Stratified on gives slightly different figures than it did.
