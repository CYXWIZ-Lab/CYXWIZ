# A 1-D CNN on mel, over whole clips

`test_08_mel_conv1d_cnn.cyxgraph` classifies spoken digits with Conv1D layers
that slide along the frames of a mel spectrogram, reading each recording
whole, whatever its length.

```
Data Input (Whole clip, 8 kHz) -> Split 80/10/10 -> Loader (batch 16, 40 epochs)
  -> Mel Spectrogram (40 bands, n_fft 256, hop 128, dB) -> Normalize (per bin)
  -> Conv1D 64 (kernel 5, same) -> ReLU -> Max Pool 1D 2
  -> Conv1D 64 (kernel 3, dilation 2, groups 64, same)    depthwise
  -> Conv1D 128 (kernel 1)                                 pointwise
  -> ReLU -> Max Pool 1D 2
  -> Global Avg Pool (Mean + std) -> Dense 64 -> ReLU -> Dropout 0.2 -> Dense 10
  -> Cross Entropy -> Adam (0.001) -> Output
```

## Data

`examples/datasets/spoken_digits`: the digits 0-9 spoken by four speakers,
400 clips at 8 kHz, one folder per digit (Free Spoken Digit Dataset,
CC BY-SA 4.0). The clips run from about 0.15 s to 2 s.

## Run it

1. Open the graph (**File > Open**, or the Asset Browser).
2. **Train**. The Data Input already names the sample.

To use your own recordings, point the Data Input at a folder of class
folders, and set `num_classes` and the sample rate.

## What each part does

- **Clip length: Whole clip** keeps every recording whole. A batch is padded
  to its longest clip and carries each clip's own number of frames.
- **Conv1D** reads the mel bands as channels and slides along the frames.
  Each Conv1D and Max Pool 1D reads each clip's own frames only: the padding
  never reaches a real output, so a clip gives the same scores in any batch.
- The **depthwise-separable** block is two Conv1D nodes: `groups` equal to
  the channels gives one filter per channel (the depthwise step, here with
  `dilation` 2, so it reads frames t-2, t and t+2), then a kernel-1 Conv1D
  mixes the channels. It needs far fewer weights than one full Conv1D.
- **Max Pool 1D** halves the frames. A clip's frames after it follow from
  its length, as in PyTorch's `MaxPool1d`.
- **Global Avg Pool** with Mean + std ends the section: each channel's mean
  and standard deviation over the clip's own frames.

## Try

- Swap the closing pool for **Global Max Pool**.
- Set the depthwise Conv1D's `groups` to 1 (a full Conv1D) and compare the
  parameter count in the model summary.
- With PyTorch chosen as the framework, **Code > Save as .py** writes the
  same model, with the padding masked before each window.
