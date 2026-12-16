kind: fixed
area: training
page: user-guide/training/fine-tune-language-models.md

A table (JSON Lines, CSV, a SQL Query result) can feed a Text Tokenizer in a training graph. The compiler treated such a graph as tabular and refused the tokenizer ("is for text data, but the selected DataInput is tabular"); a training path that holds a Text Tokenizer is now compiled as a text graph, so prompt and answer columns can be tokenised into supervised windows without an export in between.
