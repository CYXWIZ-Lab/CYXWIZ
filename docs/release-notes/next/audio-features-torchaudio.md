kind: changed
area: training
page: user-guide/training/audio.md

**Audio features are torchaudio's, computed on the training device.** The Spectrogram, Mel Spectrogram and MFCC nodes are computed on the ArrayFire device the run trains on, a whole batch at once, from one upload of the sound.

- The values change. The window is a periodic Hann window and the ends of a clip are mirrored, as `torch.stft` does; before, the window was symmetric and the ends were padded with zeros, so the first and last frames were wrong. **Train audio models again**: a model trained before reads other features now.
- The model reads a clip as `[frames, bins]`, one frame after another, instead of one long row with the frames of each bin side by side. An LSTM, a GRU or a Transformer Encoder takes the frames as its steps, and the compile report shows the shape. A Dense or a Batch Norm straight after the feature node needs a Flatten before it: Compile says so. A saved audio model that begins with Flatten has its weights in the old order, another reason to train it again.
- A Reshape to `frames,bins,1` gives a Conv2D the features as a picture.
- Clips no longer than half of `n_fft` are refused at Compile, with the two settings that fix it. They used to be padded with zeros.
