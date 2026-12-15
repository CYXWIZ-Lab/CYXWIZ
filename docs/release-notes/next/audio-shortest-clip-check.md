kind: fixed
area: training
page: user-guide/training/audio.md

With **Whole clip**, a Conv1D section was shaped by the longest recording only. A recording too short to keep a frame (or a sample of the raw waveform) through its Conv1D layers and pools gave zeros without a word, and a batch holding only such recordings stopped the run partway through. Which batch that was depended on the shuffle. Compile now checks the set's shortest recording and refuses the first layer that leaves it nothing. The message names the layer, the recording's length in seconds and frames, and the length under which recordings would have to be taken out.
