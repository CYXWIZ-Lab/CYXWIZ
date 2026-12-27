kind: added
area: training
page: user-guide/training/combine-predictions.md

**Combine Predictions node.** The new **Combine Predictions** node (Analytics) blends the prediction columns of several model steps (risks, scores, predicted times) into one new column in which a higher value means the event sooner. **Rank average** (the default) ranks each column, ties taking their average rank, scales the rank to 0 .. 1 by the rows with a value as pandas' `rank(pct=True)` does, optionally inside each value of a group column, and writes the weighted mean of the ranks; **mean** writes the weighted mean of the columns as they are. Columns in which a lower value means sooner are turned round first, and the weights are scaled to sum to 1. Rows keep their order and every input column passes through; a row with a missing prediction (or, ranking inside groups, a missing group) has no blend. The blend is marked as a model output, so a later model step with an empty feature list leaves it out.
