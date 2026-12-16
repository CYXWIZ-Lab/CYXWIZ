# Call-centre style sentiment from speech audio

`call_center_sentiment.cyxgraph` tells whether a speaker sounds **positive**,
**neutral** or **negative** from the sound of the voice alone. Nothing is
transcribed: the words do not matter, the tone does. It is the shape of a
call-centre tone check (flag calls that turn negative), trained here on
acted speech because recorded customer calls cannot be shared.

```
Data Input (audio folder, 16 kHz, 3 s) -> Split 80/10/10 -> Loader (batch 32,
  40 epochs, early stop after 10) -> Mel Spectrogram (512 / 256, 40 mels, natural log
  of the magnitudes)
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

A GeForce GTX 1050 Ti over OpenCL, 2026-12-10, the balanced default (3,261
clips: 2,609 train / 326 validation / 326 test, batches of 32, 82 an epoch).
Early stopping ended the run after 32 of 40 epochs (9 min 10 s, 13-20 s an
epoch with its validation pass) and kept epoch 22 (validation loss 0.958,
accuracy 54.9 %). **Held-out test accuracy 52.5 %** (326 clips). The CPU route
gives the same numbers epoch for epoch, more slowly.

| Epoch | Train loss | Train acc | Val loss | Val acc |
| --- | --- | --- | --- | --- |
| 1 | 1.485 | 38.2 % | 1.059 | 46.9 % |
| 2 | 1.275 | 44.3 % | 1.028 | 50.0 % |
| 4 | 1.170 | 48.5 % | 1.013 | 47.2 % |
| 8 | 0.999 | 53.6 % | 1.030 | 49.7 % |
| 12 | 0.945 | 54.5 % | 1.009 | 48.8 % |
| 16 | 0.883 | 58.0 % | 0.999 | 53.1 % |
| 20 | 0.856 | 59.8 % | 0.988 | 49.4 % |
| 22 | 0.828 | 62.1 % | 0.958 | 54.9 % |
| 24 | 0.820 | 61.4 % | 0.976 | 53.4 % |
| 28 | 0.769 | 64.4 % | 1.021 | 52.5 % |
| 32 | 0.749 | 66.5 % | 1.026 | 52.1 % |

Chance is 33 %. Tone is harder than words: the same sentence is spoken in
every emotion, and a dense network on the whole spectrogram sees each frame
at a fixed place in time. The split is by clip, not by actor, so the same
voices are in training and test; on voices it has never heard the network
does worse.

## Your own audio

Point Data Input at any folder with one sub-folder per class (`positive/`,
`neutral/`, `negative/`) of WAV, FLAC, OGG, Opus, AIFF or MP3 clips, for example segments
of calls you are allowed to use. Set **sample_rate** to the clips' rate (8000 for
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
