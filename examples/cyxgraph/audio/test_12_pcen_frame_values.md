# Pre-emphasis, PCEN and extra values per frame, over whole clips

`test_12_pcen_frame_values.cyxgraph` classifies spoken digits from a Mel
Spectrogram with its less common settings: a pre-emphasised clip, PCEN in place
of a logarithm, and three more values beside the bands of every frame.

```
Data Input (Whole clip, 8 kHz) -> Split 80/10/10 -> Loader (batch 16, 60 epochs)
  -> Mel Spectrogram (40 bands, n_fft 256, hop 80, Pre-emphasis 0.97, Scale PCEN,
                      Loudness, Zero crossings, Spectral centroid)   [frames, 43]
  -> Normalize (per bin)                                     each of the 43 values
  -> Global Avg Pool (Mean + std)                            86 values a clip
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

- **Pre-emphasis** takes 0.97 of each sample's neighbour away from it before
  the frames are cut (torchaudio's `preemphasis`). Speech is loudest at its low
  frequencies; this lifts the high ones, where s, f and t differ.
- **Scale PCEN** divides each band by its own level over about the last 0.4 s
  and takes a root (librosa's `pcen`). A quiet and a loud speaker, or a near and
  a far one, then give nearly the same values. Its settings show in **Values**
  once the scale is chosen.
- **Extra values per frame** stand after the 40 bands: how loud the frame is,
  how often the sound changes sign, and the mean frequency of its spectrum.
  Properties says how many values the model reads.
- **Normalize (per bin)** fits a mean and standard deviation for each of the 43
  values on the Train clips' real frames. It is needed here: the centroid is in
  Hz, thousands beside values of a few units. Without a Normalize, Compile warns.

## Try

- Set **Scale** to **dB** and compare: the same graph without PCEN.
- Turn the three extra values off: the model reads 40 values a frame, and the
  Dense layers after the pool follow by themselves.
- Put a **Kaldi Filterbank** (23 bands by default) in the Mel Spectrogram's
  place, to match a model trained with Kaldi. For music, a **Chroma** node gives
  12 values a frame, one for each note of the octave.
