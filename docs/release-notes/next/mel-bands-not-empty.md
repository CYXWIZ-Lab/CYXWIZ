kind: fixed
area: training
page: reference/nodes/audio/mel-spectrogram.md

**Mel Spectrogram and MFCC: no more empty mel bands.** The mel features of audio training now use torchaudio's mel filterbank (HTK scale, no normalisation), computed on the ArrayFire device. Before, each triangle was cut at whole FFT bins, and at the node's defaults (n_fft 512, 128 mels, 16 kHz) 13 of the 128 mel bands were empty for every clip: the model got a constant there. Now one is, as in torchaudio (the lowest band falls between two FFT bins; fewer mels or a larger n_fft removes it). Mel and MFCC values change, so a model trained on mel or MFCC features should be trained again. An MFCC node asking for more coefficients than mel bands is now refused instead of giving meaningless ones.
