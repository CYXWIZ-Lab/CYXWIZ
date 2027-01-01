---
title: Remove noise from recordings
description: Train a model that takes noise and echo out of recordings, from clean clips and a folder of noises, read how much it helps, and clean your recordings with it.
type: how-to
area: training
audience: user
status: experimental
since: 1.0.8
owner: training
last_reviewed: 2026-12-25
related:
  - audio.md
  - losses-and-optimizers.md
  - checkpoints-and-early-stopping.md
  - ../evaluation/test-results.md
  - ../../reference/nodes/categories/audio.md
redirect_from: []
---

Use this when you have clean recordings and want a model that cleans noisy
ones. You need no pairs of noisy and clean files: an **Audio Augmentation**
adds noise to each clean clip, the model hears the result, and the losses
compare its answer with the clip as it was before the noise.

The model does not make sound itself. For each frame of a Spectrogram it
gives a **mask**: how much of each frequency to keep. **Apply Mask** puts that
mask on the noisy sound's spectrum and turns it back into sound.

```mermaid
flowchart LR
    A[Data Loader] -- clean --> B[Audio Augmentation]
    B -- noisy --> C[Spectrogram, Normalize]
    C --> D[GRU, Dense, Sigmoid]
    D -- Mask --> E[Apply Mask]
    B -- Sound --> E
    E -- Prediction --> F[SI-SDR Loss and<br/>Multi-Resolution STFT Loss]
    A -- Targets --> F
```

To see the whole path first, open
`examples/cyxgraph/noise_removal/noise_removal.cyxgraph`. It trains on small
samples that come with the Engine and needs no graphics card.

## Before you start

- A folder of clean recordings: close to the microphone, without music or
  hum. What is in them is what the model learns to keep.
- A folder of noises, of the kind the model will meet. The noise part of
  [MUSAN](https://www.openslr.org/17/) is a common start (Creative Commons
  Attribution 4.0).
- Optional: a folder of room recordings, or let the Engine make the rooms.

## Build the graph

1. Add a **Data Input** for the clean recordings. If they are in no class
   folders, set **Labels from** to **No labels**. Set **Sample rate** to 16000
   for speech, and **Clip length** to **Random (Train)** with a **Length** of 2
   to 4 seconds.
2. Add a **Data Split** and a **Data Loader** as for any audio run.
3. Add an **Audio Augmentation** after the Data Loader and set:
   - **Applies to**: **Train, Validation and Test**. See [Noise in Validation
     and Test](#noise-in-validation-and-test).
   - **Recorded noise**: connect a second Data Input with the noises to the
     **Noise** pin ([how](audio.md#add-recorded-noise)), **Probability** 1, and
     an SNR range such as -5 to 20 dB.
   - **Gain**: **Probability** 1 and a range as wide as the levels of the
     recordings you will clean, such as -20 to 6 dB. A model that only heard
     loud clips hardly cleans a quiet recording.
   - **Room**: optional, for models that also have to remove echo.
   - **Gaussian noise**: **Probability** 0, unless you have no noise
     recordings.
   - **Frequency masks** and **Time masks**: **Probability** 0. They would hide
     from the model what it has to clean.
4. Add a **Spectrogram**: **N FFT** 512, **Hop length** 128 (a quarter of the
   window), **Scale** Natural log. Then a **Normalize** with **Statistics** set
   to **Per bin, fitted on Train**.
5. Add the model. It must keep the frames: a **GRU** or **LSTM** with **Return
   Sequences** on, then a **TimeDistributed Dense** with 257 units (N FFT / 2 +
   1), then a **Sigmoid**. Convolutions need **padding** `same` and stride 1.
6. Add an **Apply Mask**. Connect the Sigmoid to its **Mask** pin and the
   **Audio Augmentation** to its **Sound** pin.
7. Add an **SI-SDR Loss** and a **Multi-Resolution STFT Loss** (**Weight**
   0.5). Connect Apply Mask to the **Prediction** pin of both, and the **Data
   Loader** to the **Targets** pin of both: the same wire that feeds the Audio
   Augmentation.
8. Connect both losses to an **Adam** optimizer and compile.

When a **Voice Activity** stands between the Data Loader and the Audio
Augmentation, take the Targets from the Voice Activity: always from what
feeds the Audio Augmentation.

## Noise in Validation and Test

**Applies to** says which clips an Audio Augmentation changes:

| Choice | Validation and Test clips | For |
| --- | --- | --- |
| **Train** (default) | Stay as recorded | A model that has to understand noisy sound |
| **Train, Validation and Test** | Get noise too, drawn once per clip: the same in every epoch and every run | A model that takes noise out |

With **Train** there is no noise to take out of a Validation or Test clip, so
Compile refuses it for this kind of graph. The **Per bin** statistics are
fitted on the clips without noise either way.

The clean clip a loss compares with keeps the augmentation's **Gain**: it is at
the level of what the model hears. It has neither the noise nor the room.

## Read the run

The run is judged by its **SI-SDR gain**: how much closer to the clean clip
the sound is after the model than before it, in dB, as a mean over the clips.
0 dB means the model did nothing useful; below 0 it makes things worse.

- The Console shows it for each epoch, and which epoch leads:

  ```text
  Epoch 30: loss=-9.3800, si_sdr_gain=+9.5 dB, val_loss=-8.1200, val_si_sdr_gain=+8.3 dB (41.2s)
  Best so far: epoch 21, val_si_sdr_gain=+8.4 dB
  ```

- The Training Dashboard draws **SI-SDR gain (dB)** for Train and Validation.
- The best checkpoint and early stopping follow the highest validation gain.
- **Run Test** shows the gain, with **Before the model** and **After the
  model**: the SI-SDR of the noisy and of the cleaned clips.

A silent clip has no SI-SDR, and a clip that got no noise has nothing to take
out. Both are left out of the gain, and Run Test says how many. Give the noise
a probability of 1 so every clip counts.

## Clean a recording

**Tools > Clean a Recording** takes the noise out of a file with a trained
model. It reads the checkpoint folder alone, not the training data or the
graph on the canvas.

1. Open the window. It loads the last model trained or loaded in this session,
   when that run kept a best checkpoint. For another model, choose **Change
   model...** (**Choose a model...** when none is loaded) and pick a run's
   folder, or one of its checkpoint folders. A model that was not trained to
   take noise out is refused with the reason.
2. Next to **Recording**, press **Choose...** and pick the file. Any length,
   sample rate and number of channels will do.
3. Optional: choose a **Clean recording to compare with**, of the same moment.
   The window then measures how much closer to it the sound came.
4. Press **Clean**. It runs in the background with its stage on screen;
   **Cancel** stops it, and the sound before it stays.
5. **Play** the result. **After** and **Before** switch between the cleaned
   sound and the recording at the same place, also while it plays. Below are
   both waveforms and both spectra, each pair drawn to one scale.
6. Press **Save WAV...** for a 16-bit WAV file. Nothing is saved otherwise,
   and your recording stays as it is: if you pick its own name, the window asks
   first.

**Noise left in (%)** puts back part of what the model took out: 0 is as clean
as the model can, 100 is the recording as it was. A little often sounds more
natural. You hear, see and save the change at once; the model does not run
again.

### What the figures say

With a clean recording, the window shows the **SI-SDR before** and **after**
and the **Gain**, as Run Test does, for the sound you hear.

| What the window says | What to do |
| --- | --- |
| The clean recording is longer or shorter: the two are compared over the length both have | Nothing, if they start at the same time |
| The two have hardly anything in common | Choose the clean recording of the same moment. It must start at the same time and run at the same speed; a few milliseconds apart is too much |
| The clean recording is silent | Choose another one |

### What happens to the sound

- The model works at the sample rate it was trained at, with one channel. The
  recording is taken there first, several channels as their average, and the
  cleaned file has that rate and one channel. From 48000 Hz to a model of
  16000 Hz, what lies above 8000 Hz is not kept.
- The cleaned file has as many samples as the recording at that rate, so it
  stays in step with a video or another track.
- A long recording is cleaned in pieces of 10 seconds, or as long as the clips
  the model was trained on when those are longer. The pieces overlap by about a
  second and fade into each other. The model needs no more memory for an hour
  than for a minute; the recording itself is held in memory.
- A model with a layer made for one clip length (a **Flatten**) gets exactly
  such clips. A GRU, an LSTM and convolutions take any length: a short
  recording goes through them whole.
- A **Voice Activity** node in the graph shortens the training clips only. The
  silence in your recording stays.

The window takes turns with training, Run Test, Explain, Feature Importance,
Language Model Generation, Speak and Compare Voices. While one of them runs,
**Clean** is off and says why. Closing the window stops the job and frees the
model's memory.

## The two losses

- **SI-SDR Loss**: how far the clean sound stands above everything else in the
  prediction, in dB with a minus sign: lower is better, -12 means 12 dB. It
  does not see how loud the prediction is. **Remove each clip's mean first** is
  for recordings with a constant offset.
- **Multi-Resolution STFT Loss**: how far the two spectrograms are apart, at
  three window lengths. It hears the level and the shape of the spectrum. Its
  windows are in milliseconds, so they fit any sample rate; **Properties**
  shows the FFT sizes they come to.

Use them together. An SI-SDR Loss alone compiles with a warning, because the
level can drift. MSE, L1, Smooth L1 and Huber Loss can compare the samples too.
Every one of them reads each clip over its own samples, never the padding.

## Magnitude or Complex

Apply Mask's **Kind** says what the mask holds:

- **Magnitude**: one value per frequency, 0 to 1 after a Sigmoid. The sound
  keeps the noisy phase. Start here.
- **Complex**: two values per frequency, so the last layer has 514 units for an
  N FFT of 512, and a **Tanh** in place of the Sigmoid, since the values can be
  below 0. It can also mend the phase, and needs a stronger model.

## If something goes wrong

**changes the Train clips only, so Validation and Test would hear clean
recordings**: set the Audio Augmentation's **Applies to** to **Train,
Validation and Test**.

**adds no noise and no room**: connect a Data Input to the **Noise** pin, or
give **Gaussian noise** or **Room** a probability above 0.

**takes its Targets from ..., the sound the model hears**: the Targets come
from the Audio Augmentation's output. Take them from what feeds it.

**cleans the sound the model heard, and its Sound comes from ...**: connect the
Audio Augmentation's output to Apply Mask's **Sound** pin.

**needs 257 values a frame, one for each frequency**: set the units of the last
layer before Apply Mask to the number in the message.

**needs one row of the mask for each frame**: a layer changes the number of
frames. Use padding `same` and stride 1, and no pooling over time.

**the deltas it adds are no frequencies**: set the Spectrogram's **Deltas** to
**None**. A Mel Spectrogram or an MFCC cannot be masked either.

**has a hop of 256 for a window of 512** (a warning): the end of a clip can
get loud errors. Set **Hop length** to a quarter of the window.

**its Long window needs clips of more than ... samples**: the clips are too
short for that window. Make the window shorter or the clips longer.

**This model cannot clean a recording: it was not trained to take noise out**:
the run in that folder is of another kind. Choose a run whose loss compares the
sound with the clean clips.

**This model cannot clean a recording: this Engine computes audio features by
version ...**: another version of the Engine trained it, and its model would
hear something else now. Train again.

## Limits

- A graph trains on clean clips or on labels, not on both.
- **Local Debug** and **Explain** require one loss. Use **Smoke Run**
  to check supported batches with both loss bindings. Cross-Validation
  does not take these graphs.
- Run Test keeps no cleaned sounds, so there are no predictions to export. To
  hear the model, use **Tools > Clean a Recording**.
- **Clean a Recording** cleans one file at a time, and writes WAV only.
- The PyTorch code export writes the model, both losses and a loop that reads
  noisy and clean sounds; it does not mix the noise itself. TensorFlow, Keras
  and PyCyxWiz refuse the graph by name.

## Related

- [Train on audio](audio.md)
- [Losses and optimizers](losses-and-optimizers.md)
- [Checkpoints, early stopping and resume](checkpoints-and-early-stopping.md)
- [Read test results](../evaluation/test-results.md)
