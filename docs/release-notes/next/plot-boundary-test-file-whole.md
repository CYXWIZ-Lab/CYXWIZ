kind: fixed
area: evaluation
page: user-guide/evaluation/decision-boundary.md

**A network's decision boundary reads the whole Test file, once.** With a Test file given to the Data Split, the plot of a trained network split that file again with the training ratios and drew only part of its rows; it now reads every row, as Run Test does, so its counts match the test. The rows are read once per model and test: changing the grid, the shading or X and Y only runs the model again. Relinking a Plot node with **Plot the output layer** (or **Plot its input**) can now be undone with Ctrl+Z.
