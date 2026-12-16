kind: fixed
area: graph-editor
page: user-guide/training/speech-data.md

On a paired speech graph, Compile no longer tells you to choose Head, Centre or Random on the Data Input when a layer needs one number of frames: paired speech has no clip mode. It now says that a paired speech batch is as long as its longest recording, and asks you to end the frames first with an LSTM, GRU or RNN or a Global Avg / Max Pool. The warning on a pool that reads the padding says the same.
