# A TDNN on MFCC, over whole clips

`test_09_mfcc_tdnn.cyxgraph` classifies spoken digits with a time-delay
neural network (TDNN), the frame layers of x-vector speaker models, written
as Conv1D layers over the frames of each whole recording.

```
Data Input (Whole clip, 8 kHz) -> Split 80/10/10 -> Loader (batch 16, 40 epochs)
  -> MFCC (20 coefficients, 40 mel bands, n_fft 256, hop 128) -> Normalize (per bin)
  -> Conv1D 64 (kernel 5, same)               frames t-2 .. t+2
  -> ReLU -> Conv1D 64 (kernel 3, dilation 2)  frames t-2, t, t+2
  -> ReLU -> Conv1D 64 (kernel 3, dilation 3)  frames t-3, t, t+3
  -> ReLU -> Conv1D 64 (kernel 1) -> ReLU -> Conv1D 128 (kernel 1) -> ReLU
  -> Global Avg Pool (Mean + std)              statistics pooling
  -> Dense 64 -> ReLU -> Dense 10 -> Cross Entropy -> Adam (0.001) -> Output
```

## Data

`examples/datasets/spoken_digits`: the digits 0-9 spoken by four speakers,
400 clips at 8 kHz, one folder per digit (Free Spoken Digit Dataset,
CC BY-SA 4.0).

## Run it

1. Open the graph (**File > Open**, or the Asset Browser).
2. **Train**. The Data Input already names the sample.

## What each part does

- **Dilation** spreads a kernel's taps apart: kernel 3 at dilation 2 reads
  frames t-2, t and t+2. Stacked, the three layers give each output frame 15
  input frames of context (5, then 4 more on each side, then 6 more) with
  only 3 to 5 taps per layer.
- `padding` **same** keeps the frames: `dilation * (kernel - 1) / 2` on each
  side.
- Every Conv1D reads each clip's own frames only, so a clip gives the same
  scores whatever the batch's longest clip.
- **Statistics pooling** (Global Avg Pool with Mean + std) turns each clip's
  frames into one row: each channel's mean and standard deviation over the
  clip's own frames.

## Try

- Raise `dilation` on the third layer to 4 for a wider context.
- Compare with `test_07_mfcc_statistics_pooling.cyxgraph`, which pools the
  MFCC directly with no frame layers.
