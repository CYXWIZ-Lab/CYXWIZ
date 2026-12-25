# Tiny text to speech

**Graph:** `tiny_tts.cyxgraph`. **Guide:**
[Load recordings with their text](../../../docs/user-guide/training/speech-data.md).

A small model that turns a text into sound, in one of three voices. It trains
from text and exact durations, then **Tools > Speak** says what you type.

```
Data Input -> Data Split -> Data Loader
  text ------> Embedding -> Positions -> 2 Transformer Encoders --+
  speaker ---> Embedding ------------------------------- Add <----+
                                                          |
                +-----------------------------------------+
                |-> Duration head -> MSE Loss (weight 0.1) <- durations
                +-> Length Regulator (durations) -> 2 Transformer Encoders -> Mel head -> L1 Loss
  audio -----> Mel Spectrogram -> Normalize (per bin) ---------------------------------> Targets
                                                                 Mel head -> Mel to Audio
```

36,649 parameters. The Length Regulator repeats each character's vector for as
many Mel frames as the character lasts: the data's durations while training,
the duration head's when it speaks.

## The data, and what you will hear

`examples/datasets/tiny_speech`: 360 recordings, 164 seconds at 8 kHz, 2.7 MB.
**It is not speech.** No person was recorded and no word means anything. Each
character is one sound, so you can check what the model says:

| Character | Sound |
| --- | --- |
| `a` `e` `i` `o` `u` `l` `m` `n` | A tone: 400, 480, 576, 691, 829, 995, 1194, 1433 Hz |
| `s`, `f` | A hiss, high (2800 to 3700 Hz) or lower (1700 to 2500 Hz) |
| space | Silence |

| Speaker | Pitch | Speed |
| --- | --- | --- |
| `low` | 0.8 times | 0.8 times |
| `mid` | as in the table | 1 |
| `high` | 1.25 times | 1.25 times |

`utterances.csv` has the columns `file`, `text`, `speaker` and `durations`: the
Mel frames (128 samples) of each character. They are exact, since the
recordings are made from them. `make_tiny_speech.py` beside the folder writes
the same files again on any machine.

A model of real speech needs hours of recordings of one or more people and a
much larger network. This one shows the whole path, from the table to the
sound, in minutes.

## Run it

1. Open the graph (**File > Open**, or the Asset Browser).
2. Select **Train** (F5). It runs 40 epochs of 18 batches.
3. Select **Run Test** for the losses on the 36 held-out recordings.
4. Open **Tools > Speak**. It loads the model just trained. Type a text of the
   characters above, such as `fen so mil`, pick a **Speaker** and select
   **Generate**, then **Play**.

## What to expect

Seven trainings from different seeds (the graph's own, 7, and 1 to 6):

| Figure | Range |
| --- | --- |
| Validation loss after the first epoch | 0.79 to 0.93 |
| **Run Test**, the Mel loss (L1, in normalized decibels) | 0.313 to 0.317 |
| **Run Test**, the durations loss (MSE of log(1 + frames)) | 0.0012 to 0.0019 |

Do not expect a Mel loss near 0. A hiss, for one, is different noise each time,
which no model can learn from the text.

Five texts that are not in the data, by each speaker, made 132 characters. In
all seven trainings every one had its own sound: each tone's loudest frequency
within 5.2% of its pitch (the next character is 20% away), each hiss in its
band, each space silent. At least 124 of the 132 lasted exactly the frames
they should, and the rest were one frame off.

## Limits

- The model knows ten letters and the space. **Speak** names any other
  character before you generate; it is spoken as unknown.
- The training texts are short words of 3 to 11 characters, and the model
  speaks such texts well. In a text of 29 characters, up to 9 of the 87
  characters in three voices were wrong, depending on the training. In
  `aeioulmn`, a run of vowels no training text has, up to 4 of 24 were.
- The sound is Griffin-Lim's: clear pitches with some buzz.

## Try

- In **Speak**, set **Speed** to 0.5: each character lasts twice as long, at
  the same pitch.
- Generate one text with each **Speaker**, and compare the Mels: the same
  shape, higher and shorter from `low` to `high`.
- With PyTorch chosen as the framework, **Code > Save as .py** writes the same
  model with its two losses.
