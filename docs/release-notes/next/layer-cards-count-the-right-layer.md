kind: fixed
area: main-window
page: main-window/model-window.md

In a graph with a **Conv1D**, or with an **LSTM**, **GRU** or **RNN** first on time-series rows, Properties and the Model window put each layer's parameters on the layer after it: the Conv1D showed 0 and the Batch Norm after it the Conv1D's count. The frozen totals and the names in the **Health** view were off in the same way. They now name the layer that holds the weights. Training was not affected.

Properties no longer cuts the labels of **What it does** in a narrow panel. Before an audio Data Input is loaded, a layer's card shows no shape instead of "[]", and says that the sequence lengths are known after loading.
