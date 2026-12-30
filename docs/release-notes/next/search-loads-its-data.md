kind: fixed
area: training
page: user-guide/training/hyperparameter-search.md

**A search started before its data is loaded trains on the data it loads.** Loading can give the dataset another name, and the trials kept asking for the old one: every trial failed. Training an architecture search's best versions, a cross-validation and a learning curve had the same fault. A cross-validation could then fold the finished table without running the data steps again for each fold.

- Opening another graph while a run's data loads stops that run, instead of training the other graph.
- The versions of an architecture search train only on the graph they were made from.
