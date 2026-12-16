# An M5-style CNN on the raw waveform, over whole clips

`test_11_raw_waveform_m5.cyxgraph` classifies spoken digits from the samples
themselves: no Spectrogram, Mel Spectrogram or MFCC node. A strided Conv1D
learns its own filter bank, and Batch Norm runs after every Conv1D.

```
Data Input (Whole clip, 8 kHz) -> Split 80/10/10 -> Loader (batch 16, 40 epochs)
  -> Normalize (per clip)
  -> Conv1D 32 (kernel 80, stride 16) -> Batch Norm -> ReLU -> Max Pool 1D 4
  -> Conv1D 32 (kernel 3, same)       -> Batch Norm -> ReLU -> Max Pool 1D 4
  -> Conv1D 64 (kernel 3, same)       -> Batch Norm -> ReLU -> Max Pool 1D 4
  -> Conv1D 64 (kernel 3, same)       -> Batch Norm -> ReLU
  -> Global Avg Pool (mean) -> Dense 10
  -> Cross Entropy -> Adam (0.01) -> Output
```

## Data

`examples/datasets/spoken_digits`: the digits 0-9 spoken by four speakers,
400 clips at 8 kHz, one folder per digit (Free Spoken Digit Dataset,
CC BY-SA 4.0). The clips run from 1,556 to 10,504 samples (about 0.19 s
to 1.3 s).

## Run it

1. Open the graph (**File > Open**, or the Asset Browser).
2. **Train**. The Data Input already names the sample.

To use your own recordings, point the Data Input at a folder of class
folders, and set `num_classes` and the sample rate. Keep the batch size at 2
or more: Batch Norm learns from the batch.

## What each part does

- **No feature node**: each clip reaches the model as `[samples, 1]`, one
  value a step. Compile notes it on the Data Input.
- **Clip length: Whole clip** keeps every recording whole. A batch is padded
  to its longest clip and carries each clip's own number of samples.
- **Normalize, Per clip**: each clip scaled by the mean and standard
  deviation of its own samples, so a quiet speaker and a loud one reach the
  first layer at the same level.
- **Conv1D 32, kernel 80, stride 16**: 32 learned filters, each 80 samples
  (10 ms) long, placed every 16 samples (2 ms). It does the work of a
  spectrogram with filters the training chooses, and cuts the steps the next
  layers read by 16.
- **Batch Norm** after each Conv1D normalises each channel over the batch's
  real steps only: the padding after a shorter clip changes neither its mean
  nor its variance, and stays 0.
- **Max Pool 1D 4** keeps the largest of every four steps. Every Conv1D,
  Batch Norm and pool reads each clip's own steps only, so a clip gives the
  same scores in any batch (with Batch Norm, once training ends and it uses
  its running statistics).
- **Global Avg Pool** averages each channel over the clip's remaining steps:
  64 values whatever the clip's length.

A clip's steps through the model, for the shortest and the longest clip:

| After | 1,556 samples | 10,504 samples |
| --- | --- | --- |
| Conv1D k80 s16 | 93 | 652 |
| Max Pool 1D 4 | 23 | 163 |
| Max Pool 1D 4 | 5 | 40 |
| Max Pool 1D 4 | 1 | 10 |

## How it differs from M5

M5 is the 5-layer network of Dai et al., *Very Deep Convolutional Neural
Networks for Raw Waveforms* (2017); torchaudio's speech command tutorial
trains a smaller version. This graph follows the tutorial, with these
changes:

- **Filters and stride**: 32, 32, 64, 64 filters and a first stride of 16,
  as the tutorial. The paper uses 128 filters and stride 4 on longer clips.
- **Kernel 3 padded (`same`)**, where M5 does not pad: on clips this short
  each unpadded Conv1D would take two more steps away.
- **Three pools, not four**: the shortest clip has 93 steps after the first
  Conv1D. Four pools of 4 (with unpadded kernels) leave it none: torchaudio's
  M5 gives it no output. With three pools and padded kernels it keeps one
  step.
- **Normalize per clip** before the first layer. The tutorial feeds the
  samples as they are.
- **Adam at 0.01 with no weight decay**, the tutorial's learning rate.

## Try

- Set the first Conv1D's stride to 8 and compare the accuracy and the time
  per epoch: twice the steps for every later layer.
- Replace the first Conv1D, its Batch Norm and ReLU with a **Mel
  Spectrogram** node, and compare with `test_08_mel_conv1d_cnn.cyxgraph`.
- With PyTorch chosen as the framework, **Code > Save as .py** writes the
  same model: each Batch Norm normalises the real steps only, and the padding
  is masked before each window.
