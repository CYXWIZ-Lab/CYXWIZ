kind: fixed
area: training
page: concepts/data-bigger-than-memory.md

A text label column (for example `churn` holding `no` and `yes`) on a table kept on disk now trains with BCE and BCE With Logits. Before, every target of such a run was read as 0, so the model learned the first class only and its validation accuracy was the share of that class; the same table in memory trained correctly. A table on disk now gives the same targets and the same loss as in memory for every loss: 0 / 1 for BCE and BCE With Logits, the class number for Cross Entropy. Runs of a text label on disk with BCE or BCE With Logits change: train them again.
