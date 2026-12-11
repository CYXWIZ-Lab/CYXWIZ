kind: changed
area: training
page: concepts/padded-token-rows.md

A bidirectional LSTM, GRU or RNN with **Return Sequences** off now gives the next layer the forward direction after the last step joined with the reverse direction after the first step, where it has read the whole sequence, as PyTorch's `torch.cat([h_n[-2], h_n[-1]], 1)` and Keras' `Bidirectional(return_sequences=False)` do. Before, its reverse half was taken at the last step too, where the reverse direction had read only the last token. **Results change** for every bidirectional recurrent classifier or regressor (a model trained before reads its inputs differently now: train it again). One-direction layers and layers that return sequences are unchanged. The PyTorch export writes the same join.
