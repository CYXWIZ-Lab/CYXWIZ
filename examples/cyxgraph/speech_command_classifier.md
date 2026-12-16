# Spoken digits from a mel spectrogram (the Audio classification starter)

`speech_command_classifier.cyxgraph` is the **Audio classification**
starter: it recognises the digits zero to nine spoken in short clips. Each
clip becomes a mel spectrogram and a small dense network learns the digits
from it. The tutorial [Classify audio](../../docs/tutorials/audio-classification.md)
walks through it node by node.

```
Data Input (class folders, 8 kHz, Head 1 s) -> Train/Val Split 80/10/10
  -> DataLoader (batch 16, up to 60 epochs, early stop after 15)
  -> Mel Spectrogram (512 / 256, 40 mels, natural log of the magnitudes)
  -> Normalize (per clip)
  -> Flatten (32 x 40 = 1,280) -> BatchNorm
  -> Dense 256 -> ReLU -> Dropout 0.3 -> Dense 128 -> ReLU -> Dropout 0.2
  -> Dense 10 -> CrossEntropy -> Adam (0.001) -> Output
```

## Data

`examples/datasets/spoken_digits`, in the repository: the digits 0-9 spoken
by four speakers (george, jackson, lucas, theo), ten takes each, 400 WAV
clips at 8 kHz, one folder per digit (Free Spoken Digit Dataset,
CC BY-SA 4.0). The clips run from 1,556 to 10,504 samples (0.19 s to 1.3 s,
0.48 s on average). **Clip length: Head** with 1 s keeps the first 8,000
samples of each clip and pads the shorter ones; six clips are longer and lose
their end.

## Run it

1. On an empty canvas select **Open an example graph**, then **Audio
   classification** (or **File > Open** this file).
2. **Train** (F5). The Data Input already names the sample.
3. **Run Test** (F8) and open **Confusion matrix** in **Results > Test**.

## What to expect

The test part is 40 clips, four of each digit, so one clip is 2.5 points of
accuracy. A single run says little; these are many runs of the graph as
committed, each trained to its early stop and tested with the best
validation epoch restored (the default).

Measured on the CPU (ArrayFire CPU back end), every setting as saved. The
graph sets no model seed, so each run starts from new weights; here the
weights and the batch order were seeded so the runs can be repeated:

| What changes between the runs | Runs | Test accuracy: mean (standard deviation) | Lowest - highest |
| --- | --- | --- | --- |
| The model's starting weights and the batch order (seeds 42 and 1-20), the same split | 21 | 89.0% (2.8) | 85.0% - 95.0% |
| Which clips are Train, Validation and Test (split seeds 1-10), seed 42 | 10 | 92.5% (4.2) | 82.5% - 97.5% |

Guessing the commonest digit scores 10%. The runs stopped early after 25 to
52 epochs (best epoch 10 to 37), well short of the 60 planned. With the
saved split, the usual mix-ups were a 5 read as 9 and a 7 read as 5.

The graph's own PyTorch code (**Code > Save as .py**), trained on the
Engine's features of the same clips with the same batch size, epochs and
early stopping, scores 89.6% (3.5) over the same 21 seeds: the same as the
Engine's runs within their spread.

The same graph on the GPU back ends (an NVIDIA GTX 1050 Ti), seeds 42 and
1-4, the saved split:

| Back end | Seed 42 | Seeds 42 and 1-4: mean (lowest - highest) |
| --- | --- | --- |
| CPU | 90.0% (36 epochs, best 21) | 90.5% (87.5% - 95.0%) |
| CUDA | 90.0% (36 epochs, best 21) | 90.5% (87.5% - 92.5%) |
| OpenCL | 90.0% (36 epochs, best 21) | 89.0% (85.0% - 92.5%) |

Seed 42 gives the same run on all three. With other seeds a back end's run
can part from the CPU's after some epochs (floating-point sums on another
device are not bit for bit the same); the differences stay within the
seeds' spread.

The four speakers speak in Train, Validation and Test alike, so these
numbers are for voices the model has heard. On a voice it has never heard
the accuracy is much lower:

| Held-out speaker | Test accuracy, seeds 42, 1 and 2 |
| --- | --- |
| george | 36%, 34%, 39% |
| jackson | 57%, 64%, 65% |
| lucas | 26%, 35%, 29% |
| theo | 67%, 65%, 72% |

Each row trains on the other three speakers (270 clips for Train, 30 for
Validation) and tests on all 100 clips of the fourth: 49% on average, from
26% to 72%. The model has learned these four voices more than the digits:
for any voice, train on many speakers (Speech Commands, for example).

To measure that yourself, give the held-out speaker's clips their own Data
Input wired to the Data Split's **Test** input (see
[Split images and audio](../../docs/user-guide/data-studio/split-images-and-audio.md)).

## Try

- Set the Mel Spectrogram's **N Mels** to 64 and compare with **Train >
  Test > Compare Test Results...**. With 40 test clips, run each graph with a
  few seeds before you read a difference of a clip or two.
- Set **Clip length** to **Whole clip** to keep each clip whole, and compare
  with `audio/test_08_mel_conv1d_cnn.cyxgraph`, which reads whole clips with
  Conv1D layers.
- Point the Data Input at a larger set of class folders (Speech Commands,
  16 kHz), set the sample rate to 16,000 and `num_classes` to the number of
  folders.
