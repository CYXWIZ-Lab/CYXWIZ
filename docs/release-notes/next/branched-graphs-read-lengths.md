kind: changed
area: training
page: concepts/padded-token-rows.md

Padded token rows through a graph with branches now reach its LSTM, GRU, RNN and attention layers with each row's length, as in a graph without branches: the lengths follow the links, through an Add, Multiply or Average of branches and a Concatenate or Split on the feature axis. Before, a graph with branches read no lengths and trained on the padding. **Results change** for such graphs on padded rows; the PyTorch export packs the same layers.
