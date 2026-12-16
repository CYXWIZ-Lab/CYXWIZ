kind: added
area: training
page: user-guide/training/speech-data.md

A graph on a paired speech Data Input's named pins now trains and is tested. Train reads the Data Split's Train, Validation and Test rows on each pin, fits the character vocabulary and the speaker map on the Train rows, and keeps them with the model and in every checkpoint, so a resumed run and Run Test read the same ones. Run Test reports the test loss and accuracy and keeps no per-row results. A wired speaker pin whose Validation or Test rows now have speakers with no Train rows stops the run in Compile's words. Metric learning, cross-validation and learning curves refuse such a graph by name, and a Server Node does not train it.
