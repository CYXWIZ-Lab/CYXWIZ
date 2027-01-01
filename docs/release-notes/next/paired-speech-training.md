kind: added
area: training
page: user-guide/training/speech-data.md

A graph on the Data Loader's pins of recordings with their texts now trains and is tested. Each part runs on its own pin, and the loss reads the part bound to its Targets (an integer part given to a regression loss is read as decimals). Train reads the Data Split's Train, Validation and Test rows, fits the character vocabulary and the speakers' numbers on the Train rows, and keeps them with the model and in every checkpoint, so a resumed run and Run Test read the same ones. Run Test reports the test loss and accuracy and keeps no per-row results, and says so. A wired speaker pin whose Validation or Test rows now have speakers with no Train rows stops the run in Compile's words. Local Debug refuses such a graph in its own words ("Local Debug runs one input; a graph with several runs in training"); metric learning, cross-validation and learning curves refuse it by name, and a Server Node does not train it.
