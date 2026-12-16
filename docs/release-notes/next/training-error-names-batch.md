kind: changed
area: training
page: troubleshooting/compile-and-training.md

A training or validation step that fails now names its batch and what the batch held before the error: "Batch 3 of epoch 1 (data Float32 [32, 98, 40], labels Int64 [32]): ...", or for a graph on a paired speech Data Input's pins each part's name, type and shape ("text Int64 [4, 37], speaker Int64 [4], audio Float32 [4, 412, 40]"). The error after the colon still names the layer. A graph on several named pins runs each part on its own pin, and its loss reads the part bound to its Targets (an integer part to a regression loss as decimals); Local Debug refuses such a graph in its own words: "Local Debug runs one input; a graph with several runs in training".
