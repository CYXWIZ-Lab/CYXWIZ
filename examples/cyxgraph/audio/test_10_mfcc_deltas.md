# MFCC with deltas and delta-deltas, over whole clips

`test_10_mfcc_deltas.cyxgraph` classifies spoken digits from the classic
speech front end: 13 MFCCs per frame, their deltas and their delta-deltas,
39 values a frame.

```
Data Input (Whole clip, 8 kHz) -> Split 80/10/10 -> Loader (batch 16, 60 epochs)
  -> MFCC (13 coefficients, 40 mel bands, n_fft 256, hop 128,
           Deltas: Delta and delta-delta, Delta window 5)   [frames, 39]
  -> Normalize (per bin)                                     each of the 39 values
  -> Global Avg Pool (Mean + std)                            78 values a clip
  -> Dense 64 -> ReLU -> Dropout 0.2 -> Dense 10 -> Cross Entropy -> Adam (0.002) -> Output
```

## Data

`examples/datasets/spoken_digits`: the digits 0-9 spoken by four speakers,
400 clips at 8 kHz, one folder per digit (Free Spoken Digit Dataset,
CC BY-SA 4.0).

## Run it

1. Open the graph (**File > Open**, or the Asset Browser).
2. **Train**. The Data Input already names the sample.

## What each part does

- **Deltas** on the MFCC node appends each coefficient's change over time:
  d(t) = (1 (c(t+1) - c(t-1)) + 2 (c(t+2) - c(t-2))) / 10 with a window of 5,
  torchaudio's `compute_deltas`. **Delta and delta-delta** appends the deltas'
  own change after them. Properties shows `[frames x 39]`.
- Each clip's deltas use its own frames: at its first and last frame the frame
  itself is repeated past the end, never the padding of a shorter clip in the
  batch.
- **Normalize (per bin)** fits a mean and standard deviation for each of the
  39 values on the Train clips' real frames.
- **Statistics pooling** (Global Avg Pool with Mean + std) turns each clip's
  frames into one row: each value's mean and standard deviation over the
  clip's own frames. The standard deviation of the deltas says how fast the
  sound changes.

## Try

- Set **Deltas** to **None** and compare with
  `test_07_mfcc_statistics_pooling.cyxgraph`, which pools 20 MFCCs without
  deltas.
- Widen the **Delta window** to 9 for smoother, slower deltas.
- Add an **Audio Augmentation** with frequency masks before the MFCC node: a
  masked band is set to 0 in the coefficients and at the same place in their
  deltas and delta-deltas.
