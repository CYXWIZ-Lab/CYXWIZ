kind: fixed
area: training
page: reference/nodes/normalization/groupnorm.md

**GroupNorm** and **InstanceNorm** nodes are now part of the trained model. Compile left them out without a message, so a graph with one trained as if the node was not there. Train an affected graph again; a model saved from it does not have the layer.
