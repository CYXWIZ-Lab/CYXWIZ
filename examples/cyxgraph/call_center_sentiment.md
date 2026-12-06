# Call-centre style sentiment from speech audio

`call_center_sentiment.cyxgraph` tells whether a speaker sounds **positive**,
**neutral** or **negative** from the sound of the voice alone. Nothing is
transcribed: the words do not matter, the tone does. It is the shape of a
call-centre tone check (flag calls that turn negative), trained here on
acted speech because recorded customer calls cannot be shared.

```
Data Input (audio folder, 16 kHz, 3 s) -> Split 80/10/10 -> Loader (batch 32,
  40 epochs, early stop after 10) -> Mel Spectrogram (512 / 256, 40 mels, log)
  -> Flatten -> BatchNorm -> Dense 256 -> ReLU -> Dropout 0.3
  -> Dense 128 -> ReLU -> Dropout 0.3 -> Class scores (3)
  -> CrossEntropy (targets from the Loader's labels) -> Adam 0.0001 -> Output (3)
```

It is built like `speech_command_classifier.cyxgraph`: each folder of clips is
one class, the Mel Spectrogram node makes the features, and the BatchNorm
after Flatten scales each mel feature (without it a dense net on log-mel
values learns very slowly).

## Data: CREMA-D

The clips are not in the repository. `examples/datasets/make_speech_sentiment.py`
downloads them and sorts them into `examples/datasets/speech_sentiment/`,
where the graph's Data Input looks (that folder is git-ignored).

- **Dataset**: CREMA-D, the Crowd-sourced Emotional Multimodal Actors Dataset
  (H. Cao, D. G. Cooper, M. K. Keutmann, R. C. Gur, A. Nenkova, R. Verma,
  IEEE Transactions on Affective Computing, 2014): 7,442 clips of 91 actors
  (48 male, 43 female, ages 20-74) speaking 12 sentences in six emotions,
  16 kHz mono WAV, about 2.5 s each.
- **Source**: <https://github.com/CheyneyComputerScience/CREMA-D>; the audio
  comes over HTTPS from GitHub's file storage, no sign-in.
- **Licence**: Open Database License (ODbL 1.0); the clips themselves under
  the Database Contents License (DbCL 1.0). The script writes
  `ATTRIBUTION.csv` beside the clips (file, acted emotion, source, licence).
  Keep it with any copy you share.

The label is the emotion the actor was asked to act (the third part of the
file name, e.g. `1001_DFA_ANG_XX.wav`). The six emotions become three
sentiments:

| Folder | CREMA-D emotions | Clips in the dataset |
| --- | --- | --- |
| `positive/` | happy (HAP) | 1,271 |
| `neutral/` | neutral (NEU) | 1,087 |
| `negative/` | anger (ANG), disgust (DIS), fear (FEA), sadness (SAD) | 5,084 |

CREMA-D has no calm or surprised clips, so happy is the only positive
emotion. By default the script keeps the classes balanced: each gets as many
clips as the smallest (1,087; negative takes its four emotions in turn), about
250 MB. The clips are picked in a fixed shuffled order, so a small sample
still spans the actors.
One sadness clip (`1076_MTI_SAD_XX.wav`) holds only silence; the script
skips it and takes the next one.

## Run it

1. Prepare the data (Python 3, standard library only):

   ```bash
   python examples/datasets/make_speech_sentiment.py                     # balanced, 3 x 1,087 clips
   python examples/datasets/make_speech_sentiment.py --max-per-class 150 # quick try, about 35 MB
   python examples/datasets/make_speech_sentiment.py --all               # all 7,442 clips, unbalanced
   python examples/datasets/make_speech_sentiment.py --out ../my_data/speech_sentiment
   ```

   A rerun downloads only the clips that are missing. With `--out`, double-click
   **Data Input** in the graph and point it at that folder.
2. Open `examples/cyxgraph/call_center_sentiment.cyxgraph`. The Data Input
   finds `examples/datasets/speech_sentiment` from the graph's folder.
3. **Train**.

## What one run gave

This PC, CPU route (ArrayFire CPU), 2026-12-06. The CPU and the OpenCL route
gave the same numbers epoch for epoch, but on NVIDIA OpenCL this graph stops
after a few epochs (see the Engine's known issues): train it on the CPU.

**Quick sample** (`--max-per-class 150`: 360 train / 45 validation / 45 test
clips): early stopping ended the run after 27 epochs (4 min 36 s) and kept
epoch 17 (validation loss 1.040). **Held-out test accuracy 51.1 %** (45 clips).

**Balanced default** (3,261 clips: 2,609 train / 326 validation / 326 test),
the first 12 epochs; the run was stopped there because each validation pass
took longer than the last (about 9 minutes at epoch 12; also a known issue):

| Epoch | Train loss | Train acc | Val loss | Val acc |
| --- | --- | --- | --- | --- |
| 1 | 1.451 | 37.9 % | 1.152 | 41.7 % |
| 2 | 1.262 | 43.8 % | 1.085 | 46.9 % |
| 3 | 1.221 | 45.7 % | 1.058 | 48.8 % |
| 4 | 1.170 | 44.8 % | 1.063 | 43.3 % |
| 5 | 1.094 | 49.0 % | 1.028 | 47.9 % |
| 6 | 1.052 | 51.0 % | 1.000 | 50.6 % |
| 7 | 1.063 | 50.9 % | 1.004 | 50.6 % |
| 8 | 1.052 | 52.0 % | 1.006 | 52.8 % |
| 9 | 1.001 | 54.0 % | 1.044 | 48.5 % |
| 10 | 1.007 | 53.0 % | 1.011 | 48.5 % |
| 11 | 0.968 | 53.9 % | 1.000 | 50.6 % |
| 12 | 0.956 | 54.4 % | 1.010 | 47.2 % |

Chance is 33 %. Tone is harder than words: the same sentence is spoken in
every emotion, and a dense network on the whole spectrogram sees each frame
at a fixed place in time. The split is by clip, not by actor, so the same
voices are in training and test; on voices it has never heard the network
does worse.

## Your own audio

Point Data Input at any folder with one sub-folder per class (`positive/`,
`neutral/`, `negative/`) of WAV, FLAC, OGG or AIFF clips, for example segments of
calls you are allowed to use. Set **sample_rate** to the clips' rate (8000 for
telephone audio) and **max_duration** to the segment length; longer clips are
cut, shorter ones padded. More or fewer classes: one folder each, and set
**num_classes** to match.

## Try

- **New voices.** Move whole actors (the first part of the file name, for
  example `1091_`) into a separate folder of class folders and test on it, to
  see how the model does on voices it never heard.
- **MFCC.** Swap the Mel Spectrogram for an MFCC node (13-40 coefficients):
  far fewer features per clip for the first Dense layer.
- **More data.** `--all` takes every clip; negative then has four times the
  clips of the others, so watch the per-class results, not only accuracy.
