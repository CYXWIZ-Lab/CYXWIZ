---
title: Train a voice from real recordings
description: Train a text to speech model on hours of one person's recordings and their text alone, hear it speak, and know what to expect of it.
type: how-to
area: training
audience: user
status: experimental
since: 1.0.8
owner: training
last_reviewed: 2026-12-25
related:
  - speech-data.md
  - train-and-watch.md
  - checkpoints-and-early-stopping.md
redirect_from: []
---

Use this to make a model that reads any text aloud in one person's voice. You
need recordings of short sentences and what is said in each; no timing is
needed, since the model finds which sound belongs to which letter while it
trains. The steps use LJSpeech, a public data set, and a graph that comes with
the Engine. Your own recordings go the same way.

For a first try that takes minutes, train the made-up sounds of
[the tiny example](speech-data.md#try-the-whole-path-on-an-example) first.

## Before you start

- A graphics card with 4 GB or more. The example takes about 5 minutes an epoch
  on an NVIDIA GTX 1050 Ti, 30 epochs in all: 2.5 to 3 hours. A processor is
  far too slow for it.
- 5 GB of free disk space for the download, 2 GB afterwards.
- Python 3.9 or later for the download script.

## Train the example voice

1. Fetch the recordings. In the folder that holds `examples`, run:

   ```
   python examples/datasets/make_ljspeech_voice.py
   ```

   It downloads LJSpeech 1.1 (2.7 GB, public domain), checks it, and keeps
   5,024 recordings of at most 6 seconds, 5.9 hours in all.
2. Open `examples/cyxgraph/speech/real_voice.cyxgraph` with **File > Open**.
3. Double-click **LJSpeech**, the Data Input, and select **OK**. The Engine
   opens every recording and checks every row.
4. Select **Train** (F5). First the Mel frames and the pitch of every recording
   are computed, about 4 minutes on that card. They are kept in the project's
   cache, so the next run starts at once.
5. Watch **Validation loss** in the Training Dashboard. It falls quickly for
   ten epochs and slowly after that. The Engine keeps the best epoch.
6. Open **Tools > Speak**. It loads the best epoch by itself. Type a sentence,
   select **Generate**, then **Play**.

You can listen before a run ends: select **Stop**, and Speak opens with the
best epoch so far. **Train > Resume a run** then goes on from the last epoch
that ended.

## What the graph does

| Part | Nodes | Learns |
| --- | --- | --- |
| Reads the text | Embedding, positions, three blocks of a Transformer Encoder and Conv1D layers | One vector for each character |
| Finds the timing | Means head, Monotonic Alignment | Which frames each character lasts, from the recordings |
| Predicts the timing | Two Conv1D blocks, Duration head | The same from the text alone, for Speak |
| Reads the pitch | Pitch, Duration Average, Conv1D | How high each character is said |
| Predicts the pitch | Two Conv1D blocks, Pitch head | The same from the text alone, for Speak |
| Makes the sound's frames | Length Regulator, positions, four more blocks, Mel head | The Mel frames |
| Makes the sound | Mel to Audio | Nothing: Griffin-Lim, in Speak only |

Four losses train it together: the Mel frames (weight 1), the timing means
(1), the durations (0.2) and the pitch (0.1). The guide
[Load recordings with their text](speech-data.md) explains each part.

## Use your own recordings

1. Put the recordings in a folder: one sentence each, 1 to 10 seconds, one
   person, one microphone, a quiet room. WAV, FLAC and MP3 files work.
2. Beside them, write a table with the columns `file` and `text`. The text is
   what is said, word for word. Write numbers and abbreviations as they are
   spoken: `twenty five`, not `25`.
3. In the Data Input, choose the table. On **Columns**, `file` is a **Sound**
   and `text` a **Text** column. Select `file` and set its **Sample rate** to
   the recordings'.
4. In the Mel Spectrogram, keep the settings at 22,050 Hz. At another rate, set
   **FFT size** to about 46 ms and **Hop** to about 12 ms of samples.
5. In **Pitch**, 65 to 600 Hz fits speech.

The example learned from 5.9 hours. With fewer, expect less clear words: train
with what you have, listen, and record more.

> [!IMPORTANT]
> A voice belongs to a person. Record or use someone's voice only when they
> agreed to it, and say that the speech is made by a machine.

## When it does not sound right

| What you hear | What to do |
| --- | --- |
| A voice, but hardly a word | It has trained too little: the example's words began to be clear between epochs 12 and 30. |
| Words run together or are skipped | The text and the recording differ in some rows. Listen to the clips in the Data Input and correct the table. |
| Clear words, but muffled | Expected of a model this small: it averages over the ways a sound can be said. |
| A metallic buzz | Expected: Griffin-Lim guesses the phase of the sound. Raise **Iterations** in Speak for a little less of it. |
| Out of memory | Lower **Batch size** in the Data Loader, or keep shorter recordings: `--seconds 5`. |

## Limits

- One voice in one graph as it stands. For several people, wire the
  **speaker** pin as [the tiny example](speech-data.md#try-the-whole-path-on-an-example)
  does.
- It speaks English only as the recordings do, and reads letters, not words: a
  rare spelling can come out wrong.
- **Pitch** in Speak moves the voice by up to 12 semitones. Six down and twelve
  up came out as asked; twelve down broke up, since the recordings never go
  that low.
- The sound is made by Griffin-Lim, not by a trained vocoder, so it is never as
  natural as a recording.

## Related

- [Load recordings with their text](speech-data.md): every pin, node and check.
- `examples/cyxgraph/speech/REAL_VOICE.md`: the figures of a training of this
  graph, and what was heard.
