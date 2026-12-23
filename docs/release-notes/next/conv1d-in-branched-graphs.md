kind: added
area: training
page: user-guide/graph-editor/branched-graphs.md

**Conv1D**, **Max Pool 1D** and **Avg Pool 1D** work in a graph that branches: Conv1D layers with kernels 3, 4 and 5 over the same text, a residual **Add** around a Conv1D, or a Conv1D beside an LSTM. Each branch keeps its own kernels and strides and reads each row's own steps, so the padding never changes a result. When two branches keep different steps of a shorter row, Compile refuses their Add and names both layers. Before, such a graph usually compiled and then stopped when training built its model.

Conv1D and the pools also work before and after any layer that reads or gives steps: a Conv1D into an **LSTM** or a **Transformer Encoder**, a Conv1D after one, a **Layer Norm** on its output, in one chain or on a branch, and on the characters and the frames of a voice model with a **Length Regulator**. Each layer reads the steps the windows leave of each row; a row shorter than the kernel gives 0 from the LSTM. A Dense straight after a Conv1D is still refused, and the message now names **Time Distributed**, a Dense on every step. Compile warns when a Conv1D before next-token targets reads the tokens it must predict. Code export refuses these graphs by name for now.
