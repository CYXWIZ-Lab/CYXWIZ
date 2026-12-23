kind: added
area: training
page: user-guide/graph-editor/branched-graphs.md

An **LSTM**, **GRU** or **RNN** can read a **Time Series Window**'s rows in a graph that branches: several recurrent layers side by side on the same windows, or one beside a **Dense** that reads the plain row. The rows reach the recurrent layers as steps (input width steps, one feature per column), as they do in a graph of one chain. Before, such a graph stopped when training built its model. Code export refuses it by name for now.
