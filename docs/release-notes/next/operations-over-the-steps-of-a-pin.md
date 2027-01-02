kind: changed
area: training
page: troubleshooting/compile-and-training.md

**A Tensor Mean, Sum, Max or Index Select over the steps of a pin trains.** Compile refused one on a pin whose rows each have their own length. It warns now that such a node also reads the steps that fill up the shorter rows, and names the nodes that read each row's own steps only: Global Avg / Max Pool and Attentive Pool.
