kind: fixed
area: training
page: user-guide/training/audio.md

The PyTorch code export gave an LSTM, GRU or RNN that reads a Spectrogram, Mel Spectrogram or MFCC node (through Normalize or Audio Augmentation) `input_size=512`, whatever the node gave. It now writes the feature's width: the frequency bins, the mel bands or the coefficients. The export still writes no audio features: the exported model reads them.
