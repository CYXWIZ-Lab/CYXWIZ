# Taking noise out of recordings

**Graph:** `noise_removal.cyxgraph`. **Guide:**
[Remove noise from recordings](../../../docs/user-guide/training/remove-noise.md).

A small model that learns to take noise out of a voice. It trains on clean
recordings and a folder of noises: no pairs of noisy and clean files are
needed. Then **Tools > Clean a Recording** cleans a file with it.

```
Voices -> Data Split -> Data Loader --+--> Noise (Audio Augmentation) --+--> Spectrogram (log)
                                      |      Noise pin <- Noises        |      -> Normalize (per bin)
                                      |                                 |      -> GRU 128, 2 layers
                                      |                                 |      -> Dense 129 for each frame
                                      |                                 |      -> Sigmoid
                                      |                                 |            | Mask
                                      |                                 +-- Sound -> Cleaned sound (Apply Mask)
                                      |                                                  | Prediction
                                      +-- Targets: the clips without the noise --> SI-SDR Loss
                                                                                +  STFT Loss (weight 0.5) -> Adam
```

215,169 parameters. The mask says how much of each of 129 frequencies to keep,
125 times a second.

## The data

| | Folder | What it is |
| --- | --- | --- |
| Voices | `examples/datasets/spoken_digits` | 400 clips of the digits 0-9 by four speakers, 8 kHz (Free Spoken Digit Dataset, CC BY-SA 4.0) |
| Noises | `examples/datasets/noises_and_rooms/noises` | Seven made-up noises: hum, a machine, rain, traffic |
| To clean | `examples/datasets/noisy_digits` | One voice saying eight digits, as `clean.wav` and under three made-up noises: `fan.wav`, `shower.wav`, `wind.wav` |

The **Group column** keeps each speaker in one part of the split: training
hears `george` and `jackson` (200 clips, 102 seconds), Validation `theo`, and
Test `lucas`. The files to clean hold `lucas`, and their noises are not among
the seven. So everything you hear cleaned at the end is new to the model.

The recordings of `theo` are noisy themselves and those of `lucas` are the
cleanest, which is why `lucas` is the voice to test with. It is also why the
validation gain is lower than Run Test's: the model takes out some of the noise
`theo`'s own recordings have, and that counts against it.

`make_noises_and_rooms.py` and `make_noisy_digits.py` in `examples/datasets`
write the made-up files again on any machine.

## Run it

1. Open the graph (**File > Open**, or the Asset Browser).
2. Load the recordings: double-click **Voices** and select **OK**, then the same
   with **Noises**.
3. Select **Train** (F5). It runs up to 40 epochs of 13 batches and stops when
   the validation gain has not risen for 15 epochs. It takes about 5 minutes on an NVIDIA GTX 1050 Ti and 15 on a six-core processor.
4. Select **Run Test** for the gain on the voice the model never heard.
5. Open **Tools > Clean a Recording**. It loads the model just trained. As
   **Recording**, choose `examples/datasets/noisy_digits/wind.wav`; as the clean
   recording to compare with, `clean.wav` beside it. Select **Clean**.
6. Select **Play**, and switch between **After** and **Before** while it plays.

## What to expect

Five trainings from different seeds: 7, the graph's own, and 1 to 4. The gain is
how much closer to the clean sound it came, in SI-SDR:

| Figure | Range |
| --- | --- |
| Best validation gain | 5.7 to 6.3 dB |
| **Run Test**: before the model | 3.0 dB |
| **Run Test**: SI-SDR gain | 7.1 to 8.0 dB |
| `fan.wav`, from 5.0 dB | 2.1 to 3.2 dB |
| `shower.wav`, from 5.0 dB | 7.3 to 8.1 dB |
| `wind.wav`, from 5.0 dB | 2.2 to 3.9 dB |

## What each part does

- **Noise** changes every clip of all three parts (**Applies to**: Train,
  Validation and Test): a level from 20 dB quieter to 6 dB louder, so the model
  also cleans a quiet recording; a piece of a recorded noise from 5 dB louder
  than the voice to 15 dB quieter; and in half of the clips Gaussian noise too.
  A Train clip is drawn anew each epoch. A Validation or Test clip gets the same
  noise every time, so epochs can be compared.
- Both losses take their **Targets** from the wire that feeds **Noise**: the
  clip at the same level, without the noise.
- **SI-SDR Loss** hears whether the voice is right and not how loud it is; **STFT
  Loss** hears the level and the shape of the spectrum.
- The run is judged by its **SI-SDR gain**: the best checkpoint is the epoch
  with the highest one on Validation.

## Limits

- Two voices and seven noises are very little. The model knows the general
  difference between a voice and a steady noise, and no more: a dog, music or
  another person speaking would stay in.
- It works at 8 kHz, telephone quality, and gives a cleaned file at that rate.
- A magnitude mask keeps the noisy sound's phase, so a cleaned voice under loud
  noise stays a little rough.

## Try

- In **Clean a Recording**, set **Noise left in (%)** to 10 and compare by ear.
- Clean a recording of your own. A phone's voice memo in a kitchen is a fair
  test of what two voices can teach.
- For real work, use hours of clean speech of many people and the noise part of
  MUSAN (openslr.org/17, CC BY 4.0), at 16 kHz, with the settings of the guide.
- To make clean files of your own under noises, change `make_noisy_digits.py`.
