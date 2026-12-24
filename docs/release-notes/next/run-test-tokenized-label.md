kind: fixed
area: training
page: user-guide/evaluation/test-a-trained-model.md

Run Test works on text graphs whose label column is not called `y`. The Text Tokenizer writes the label out as `y`, and training followed the new name, but Run Test (F8) and Load Checkpoint for Testing looked for the old one and stopped with "label column '...' is not in the table". They now read the same column as training.
