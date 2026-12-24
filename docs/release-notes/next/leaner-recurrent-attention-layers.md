kind: changed
area: training

Recurrent, attention and Transformer layers need less device memory to train, and give the same values as before. An LSTM, GRU or RNN with several levels, one direction and no dropout no longer copies a level's whole input at every step of the backward pass. The Transformer blocks no longer keep values they never read, including their own input. Self-attention no longer keeps separate key and value gradients, because the input gradient already holds them. In the C++ API, `MultiHeadAttentionLayer::GetLastKeyGradient()` and `GetLastValueGradient()` are therefore empty after self-attention; after cross attention they work as before.
