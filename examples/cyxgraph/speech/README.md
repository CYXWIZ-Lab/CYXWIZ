# Tiny text to speech

**Graph:** `tiny_tts.cyxgraph`. **Guide:**
[Load recordings with their text](../../../docs/user-guide/training/speech-data.md).

A small model that turns a text into sound, in one of three voices. It trains
from text and exact durations, then **Tools > Speak** says what you type.
`tiny_tts_pitch.cyxgraph` is the same model with the recordings' pitch:
[see below](#the-same-with-the-recordings-pitch).
[`real_voice.cyxgraph`](REAL_VOICE.md) is the full-size model of a real voice.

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

## The same with the recordings' pitch

**Graph:** `tiny_tts_pitch.cyxgraph`. **Guide:**
[Give the model the recordings' pitch](../../../docs/user-guide/training/speech-data.md#give-the-model-the-recordings-pitch).

**This graph shows how to wire the pitch nodes. It does not sound better than
`tiny_tts`.** In this made-up data the letter fixes the pitch: an `a` of `low`
is always the same tone. So the pitch tells the model nothing the text does
not. In real speech one sentence can be said high or low, rising or falling.
There the text does not say which, and the pitch is what the model lacks.

It is `tiny_tts` with six more nodes, 36,810 parameters:

```
  audio -----> Pitch ---- Pitch, Voiced --> Pitch average <-- durations
                                              |       ^
     Add ("With speaker") --> Pitch head -----|-------+ Predicted
       |                        |             |
       |                        +-> MSE Loss (weight 0.1) <- Targets: the average
       |                                      |
       |                                 Pitch conv (Conv1D, 32 filters, kernel 3)
       |                                      |
       +-----------------------------> Add ("With pitch") -> Length Regulator -> ...
```

- **Pitch** measures the recordings once, between 250 and 2000 Hz, since the
  tones lie there. A voice needs the defaults, 65 to 600 Hz.
- **Pitch average**, a Duration Average, gives each character the mean of its
  voiced frames.
- **Pitch conv** makes it as wide as the encodings, and **With pitch** adds it
  to them.
- **Pitch head** learns the average from the text. In **Speak** there is no
  recording to measure, so the model reads this head instead.

Run it as `tiny_tts` above. It has one more loss, the pitch head's.

### What to expect from it

Seven trainings from different seeds (the graph's own, 7, and 1 to 6), beside
the seven of `tiny_tts` above:

| On the 36 held-out recordings | With pitch | `tiny_tts` |
| --- | --- | --- |
| The Mel loss (L1) | 0.319 to 0.326 | 0.313 to 0.317 |
| The durations loss (MSE) | 0.0027 to 0.0047 | 0.0012 to 0.0019 |
| The pitch loss (MSE) | 0.51 to 0.79 | |
| Of 132 spoken characters, those as long as they should be | 111 to 124 | 124 or more |

So here the pitch costs a little. Every character of the spoken texts still had
its own sound. Those not as long as they should be were one frame off, except
one character in one training.

The validation loss moves up and down more than that of `tiny_tts`, so a
training can stop early: one of the seven did, after 36 epochs. The best epoch
is kept either way.

The pitch loss does not go near 0. For `l`, `m` and `n`, the highest tones, the
measured pitch is at times an octave low, and an `f`, which is a hiss, is at
times taken for a voiced sound. The text does not tell the model when. One
answer for every character would give 0.99.

The model has no reason to follow the pitch, and it hardly does: with the
predicted pitch moved up by 4 semitones, half of its tones moved by less than
0.05 semitones and none by 2.
