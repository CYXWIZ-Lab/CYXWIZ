kind: changed
area: training
page: user-guide/training/class-imbalance.md

Cross Entropy's `class_weight = balanced` is now worked out once from the Train part's class counts for every kind of data (a table in memory or on disk, a sparse set, images, audio), before the first batch, and the loss is built once with those weights. The Local Debug step now uses the run's weights, so on a balanced graph the debug step's loss is Train's first-batch loss, and the Smoke Run weighs its loss the same way. Before, both built the loss without the weights. A run whose data has no class labels to count (a forecast window, a graph with no label column) still stops with the reason instead of training unweighted.

When the class numbers are kept as they are (0 to K-1) and a Validation or Test row holds a class number the Train rows do not have, the run still trains, and the run log now warns that the model never learns that class from Train, naming the column, the part, the class and its rows.
