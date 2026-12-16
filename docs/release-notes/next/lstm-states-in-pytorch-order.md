kind: changed
area: sdk
page: extending/python-api-reference.md

A bidirectional LSTM with two or more layers (pycyxwiz `LSTM`, C++ `cyxwiz::LSTMLayer`) now orders its final states (`get_hidden_state()`, `get_cell_state()`) and the initial states it reads (`set_hidden_state()`, `set_cell_state()`) as PyTorch's `nn.LSTM` does: `[num_layers * 2, batch, hidden]` with index `2 * level + direction` (0 forward, 1 reverse). Before, every forward level came first and then every reverse level. GRU and RNN already used PyTorch's order, and a one-layer or unidirectional LSTM is unchanged. Code that reads or sets the states of a stacked bidirectional LSTM by index needs the new order. Training in the Engine does not read these states, so trained models and their results do not change.
