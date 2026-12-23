kind: added
area: training
page: user-guide/graph-editor/branched-graphs.md

**Conv1D**, **Max Pool 1D** and **Avg Pool 1D** work in a graph that branches: Conv1D layers with kernels 3, 4 and 5 over the same text, a residual **Add** around a Conv1D, or a Conv1D beside an LSTM. Each branch keeps its own kernels and strides and reads each row's own steps, so the padding never changes a result. When two branches keep different steps of a shorter row, Compile refuses their Add and names both layers. Before, such a graph usually compiled and then stopped when training built its model. Code export refuses it by name for now.
