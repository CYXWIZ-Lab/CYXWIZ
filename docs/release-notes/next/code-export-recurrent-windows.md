kind: fixed
area: training
page: concepts/model-formats.md

The PyTorch code export of an **LSTM**, **GRU** or **RNN** that reads a **Time Series Window**'s rows now turns each row into its time steps (input width steps, one feature per column) before the layer, as the Engine does. Before, the code handed the layer the plain row. TensorFlow, Keras and PyCyxWiz now refuse such a graph by name instead of writing that code.
