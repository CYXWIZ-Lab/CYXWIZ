kind: fixed
area: training
page: user-guide/training/labels-and-targets.md

A text graph with a Text Tokenizer trains on its label again. The label a text Data Input names (its text **Label column**) was not passed on to training, so the run read no label: the tokenizer's class column was taken as one more input (the review sentiment starter stopped with "Input features mismatch"), and the label's classes were not checked against the model's outputs.
