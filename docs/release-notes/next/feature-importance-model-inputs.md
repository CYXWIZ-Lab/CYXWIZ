kind: fixed
area: evaluation
page: user-guide/evaluation/feature-importance.md

**Feature Importance feeds the model as Run Test does.** The window now gives the model every column it was trained on, by name and in training order, scaled by the model's own Normalize, and counts the class Run Test gives each row. Before, it passed the picked table's numeric columns unscaled, so a network trained with Normalize "From the training rows" scored far below its test accuracy, and picking fewer features than the model reads gave it the wrong input width. The picked features are the scored ones; a table missing a model input, or a model whose inputs are not known, is refused with the reason. Repeats is a typed number.
