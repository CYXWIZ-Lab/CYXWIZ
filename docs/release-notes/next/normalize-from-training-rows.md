kind: added
area: training
page: reference/nodes/preprocessing/normalize.md

**Normalize measures its values from the training rows.** A new **Statistics** choice, **From the training rows**, measures the mean and std at the start of every run on the training part of the Data Split only, as one value or for each image channel (**Per**), and validation and test use the same values. The trained model keeps them with its other settings (checkpoints and `.cyxmodel`): **Run Test**, a supplied test file and a loaded checkpoint use them and never measure the test rows. Properties shows the values the last run used and what they were measured on. It is the choice for new Normalize nodes; a graph saved before keeps its typed mean and std.
