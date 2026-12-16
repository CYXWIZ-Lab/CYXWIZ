kind: fixed
area: training
page: user-guide/training/audio.md

A **Normalize** placed before an audio feature node (Spectrogram, Mel Spectrogram or MFCC), or an **Audio Augmentation** placed after it, used to compile and then run in the fixed order anyway: the Normalize scaled the features after the feature node, and the augmentation's gain and noise changed the waveforms before it. Compile now refuses both, naming the node and where it goes.
