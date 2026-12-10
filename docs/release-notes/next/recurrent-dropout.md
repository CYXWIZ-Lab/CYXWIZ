kind: added
area: training
page: concepts/padded-token-rows.md

LSTM, GRU and RNN nodes take a **Dropout** from 0 up to (not including) 1, with PyTorch's rules: it drops that share of each stacked layer's outputs while training, between the layers only, and never in validation, Run Test or inference. Before, the nodes refused any dropout but 0. With one layer the compile warns that the dropout does nothing. The RNN layer gained the dropout too (pycyxwiz `RNN(dropout=...)`). A stacked one-direction recurrent layer with dropout trains on ArrayFire on the chosen device instead of the GPU provider. Plugins built against an earlier SDK must be rebuilt (plugin API 1.6, build fingerprint `api=1.6`).
