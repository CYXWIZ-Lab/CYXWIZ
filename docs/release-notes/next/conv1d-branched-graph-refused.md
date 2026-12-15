kind: fixed
area: training
page: user-guide/graph-editor/branched-graphs.md

A graph with a Conv1D that also branched usually compiled, then stopped when training built its model, with "GraphExecutableModel module count does not match layer node ids". This happened wherever the branch was: Conv1D layers side by side, a residual Add between them, or an Add after the pool that ends them. Compile now refuses such a graph on its first Conv1D and says to keep the graph one chain. The same holds for a graph that branches and has an **LSTM**, **GRU** or **RNN** on a Time Series Window's rows: Compile refuses it by name. Conv1D layers side by side, such as kernels 3, 4 and 5 over the same text, are planned for a later version.
