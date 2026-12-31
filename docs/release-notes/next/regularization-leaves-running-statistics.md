kind: fixed
area: training
page: reference/nodes/normalization/batchnorm.md

An **L1 Regularization**, **L2 Regularization** or **Elastic Net** node no longer changes a **BatchNorm**'s running mean and variance. The penalty was applied to them at every optimizer step as if they were weights, so validation, testing and saved models used shrunken statistics (3.6 % too small a variance after six steps in the test). They also no longer count toward the clipped gradient norm of such a graph. The trained values now match PyTorch. Graphs without a regularization node are unchanged; train an affected model again to correct its statistics.
