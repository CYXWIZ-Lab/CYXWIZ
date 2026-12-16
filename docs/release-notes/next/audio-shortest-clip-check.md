kind: fixed
area: training
page: user-guide/training/audio.md

With **Whole clip**, a Conv1D section was shaped by the longest recording only. A recording too short to keep a frame (or a sample of the raw waveform) through its Conv1D layers and pools gave zeros without a word, and a batch holding only such recordings stopped the run partway through. Which batch that was depended on the shuffle. Compile now checks the shortest recording of the training dataset, and of each Validation or Test dataset wired to the Data Split, and refuses the first layer that leaves it nothing. The message names the layer, the dataset and its part, the recording's length in seconds and frames, and the length under which recordings would have to be taken out. Training and Run Test check a wired dataset again when they read it, in case it was loaded or replaced after Compile.
