kind: added
area: extending
page: sdk/cpp-api/cyxwiz/audio_dsp.md

`cyxwiz/audio_dsp.h` adds features checked against librosa: `Pcen(features, spec, pcen)` (per-channel energy normalization in place of the logarithm; the average starts at the clip's first frame, where librosa starts it at 1), `ChromaFilterbank` and `ChromaSpectrogram` (how much of each of the 12 pitch classes a frame holds; the tuning is 0 unless given), and one value per frame, on the spectrogram's own frames: `RmsEnergy`, `ZeroCrossingRate`, `SpectralCentroid`, `SpectralBandwidth` and `SpectralRolloff`. Additive: the plugin API version does not change.
