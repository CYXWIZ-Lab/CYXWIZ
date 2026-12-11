kind: added
area: evaluation
page: user-guide/evaluation/decision-boundary.md

**A Plot node draws the decision boundary of a network trained in the Engine.** Link a Plot node to a network's output layer (the layer linked into the loss) or to its Output node: after Train, the plot runs the trained model (the last one trained, or a loaded checkpoint) on a grid over two of its input columns, each grid point scaled by the model's own Normalize, and puts the rows of its last Run Test on top with the wrong ones ringed; the counts match Run Test. Before a test it shows a sample of the training rows and offers Run Test; before training it offers Train, and after an edit of the model or its data it says so and offers Train again. A middle layer, an image model, a regressor, a sequence model, a model with several inputs and metric learning are refused with the reason. Example: `examples/cyxgraph/decision_boundary/decision_boundary_mlp.cyxgraph`.
