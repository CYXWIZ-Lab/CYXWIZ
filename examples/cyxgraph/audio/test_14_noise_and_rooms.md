# Training clips in rooms and among recorded noises

`test_14_noise_and_rooms.cyxgraph` trains on spoken digits that were recorded
close to a microphone, and makes half of them sound as if spoken in a room and
half as if a machine, rain, traffic or a mains hum were near.

```
Data Input (Whole clip, 8 kHz) -> Split 80/10/10 -> Loader (batch 16, 80 epochs)
  -> Audio Augmentation (gain, recorded rooms, recorded noise 5 to 25 dB under the voice, masks)
       Noise pin <- Data Input "Noise recordings"
       Rooms pin <- Data Input "Room recordings"
  -> Mel Spectrogram (40 bands, n_fft 256, hop 80, dB)        [frames, 40]
  -> Normalize (per bin) -> Global Avg Pool (Mean + std)      80 values a clip
  -> Dense 64 -> ReLU -> Dropout 0.2 -> Dense 10 -> Cross Entropy -> Adam (0.002) -> Output
```

## Data

`examples/datasets/spoken_digits`: the digits 0-9 spoken by four speakers,
400 clips at 8 kHz, one folder per digit (Free Spoken Digit Dataset,
CC BY-SA 4.0).

`examples/datasets/noises_and_rooms`: seven noises and four room recordings at
16 kHz, made by `examples/datasets/make_noises_and_rooms.py`. Nothing in them
was recorded, so there is no licence to follow but the repository's.

## Run it

1. Open the graph (**File > Open**, or the Asset Browser).
2. **Train**. The Data Inputs already name the samples.

## What each part does

- The two extra **Data Inputs** go straight to the **Noise** and **Rooms** pins,
  with no Data Split and no Data Loader between: their recordings are no rows of
  the run. Each reads a folder with folders inside (`noises/rain/`,
  `noises/traffic/`); the folders' names are not used.
- The recordings are at 16 kHz and the run at 8 kHz: they are taken to the run's
  rate, whole, and prepared once.
- Each Train clip draws anew every epoch, from the run's seed, the epoch and the
  clip: whether it gets a room and which, whether it gets a noise, which, from
  where in it, and how loud. A noise that ends first goes on at its beginning,
  as the 0.4 s machine does here.
- The room comes before the noise: a noise recording holds its own room.
- **Validation** and **Test** clips are read as they are. Their accuracy is on
  clean digits, so it does not show what the noise and the rooms gain, and can be
  a little lower than without them. To see the gain, test the model on
  recordings made in noise.

## Try

- Open **Room** in Properties and set **Rooms** to **Made by the Engine**: no
  recordings are needed, and each clip that gets an echo gets a room of its own.
  Compile then says that the Room recordings are not read; remove their link.
- Turn **SNR min (dB)** under **Recorded noise** down to 0: noise as loud as the
  voice.
- For real work, use real noises and rooms: the noise part of MUSAN
  (openslr.org/17, CC BY 4.0) and RIRS_NOISES (openslr.org/28, Apache 2.0).
