kind: fixed
area: graph-editor
page: user-guide/training/speech-data.md

Compile now refuses a graph on a paired speech Data Input with no Mel Spectrogram, Spectrogram or MFCC on the audio, or with an Audio Augmentation on the path, in the words the run used to refuse it with. Before, such a graph compiled and the run refused it. A paired speech set's split and Train-row checks are kept between compiles, so editing the graph no longer splits the set and fits its vocabulary again after every edit.
