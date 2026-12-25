# Voice Activity: the recordings without their silence

`test_13_voice_activity.cyxgraph` takes the quiet at both ends out of every
spoken digit before the model reads it.

```
Data Input (Whole clip, 8 kHz) -> Split 80/10/10 -> Loader (batch 16, 60 epochs)
  -> Voice Activity (Remove: silence at the ends, Hold 30 ms)
  -> Mel Spectrogram (40 bands, n_fft 256, hop 80, dB)        [frames, 40]
  -> Normalize (per bin) -> Global Avg Pool (Mean + std)      80 values a clip
  -> Dense 64 -> ReLU -> Dropout 0.2 -> Dense 10 -> Cross Entropy -> Adam (0.002) -> Output
```

## Data

`examples/datasets/spoken_digits`: the digits 0-9 spoken by four speakers,
400 clips at 8 kHz, one folder per digit (Free Spoken Digit Dataset,
CC BY-SA 4.0).

These recordings were cut close to the voice already, so there is little to
take: by the node's rule about 179 of their 194 seconds stay (92 %) with a
**Hold** of 30 ms, and 98 % with the default of 100 ms. Recordings with pauses
around the sound lose far more. See the node's **Result** for your own.

## Run it

1. Open the graph (**File > Open**, or the Asset Browser).
2. **Train**. The Data Input already names the sample.
3. Select the **Voice Activity** node. **Properties > Result** says how much of
   the recordings was kept, and how many had nothing above their background.

## What each part does

- **Voice Activity** compares every 10 ms of a recording with that recording's
  own quietest tenth, band by band. What stands above it by the **Threshold** is
  kept, with **Hold** around it; anything shorter than **Shortest sound** counts
  as silence. It runs once, when the recordings are prepared, for Train,
  Validation and Test alike, on the training device.
- It hears sound, not speech: a door is kept like a word, and a steady noise is
  background.
- **Global Avg Pool** with **Mean + std** averages over each clip's own frames.
  With the quiet at the ends gone, the means are of the digit alone.

## Try

- Set **Remove** to **All silence**: pauses inside a recording go too.
- Set **Hold (ms)** back to 100: soft beginnings and ends are safer, and more
  quiet stays.
- With **Clip length** at **Head** on the Data Input, the clip is cut after the
  silence is gone: a sound that begins late is no longer missed.
