# One real voice

**Graph:** `real_voice.cyxgraph`. **Guide:**
[Train a voice from real recordings](../../../docs/user-guide/training/train-a-voice.md).

A text to speech model of one real voice: it learns from 5.9 hours of LJSpeech
and their text alone, then **Tools > Speak** says any sentence you type.

```
Data Input -> Data Split -> Data Loader
  text --> Embedding -> Positions -> 3 x [Transformer Encoder + Conv1D 5] -> Layer Norm = encodings
  audio -> Mel Spectrogram (80 bands) -> Normalize (per bin) = Mel
  audio -> Pitch

  encodings -> Means head ----+-> Monotonic Alignment (with the Mel) = durations
                              +-> Length Regulator -> MSE Loss with the Mel
  encodings -> 2 x Conv1D -> Duration head -> MSE Loss (0.2) with the durations
  encodings -> 2 x Conv1D -> Pitch head ----> MSE Loss (0.1) with the pitch of each character
  encodings + Conv1D(pitch of each character) -> Length Regulator (durations)
            -> Positions -> 4 x [Transformer Encoder + Conv1D 9] -> Mel head -> L1 Loss with the Mel
                                                                    Mel head -> Mel to Audio
```

5,264,706 parameters. `../speech/README.md` explains the smaller graph this
one grew from.

## The data

LJSpeech 1.1 (K. Ito and L. Johnson, 2017,
[keithito.com/LJ-Speech-Dataset](https://keithito.com/LJ-Speech-Dataset)): one
woman reading non-fiction books in English, public domain. The recordings are
not in the repository. This fetches them (2.7 GB), checks the archive's SHA-256
and keeps 5,024 recordings of at most 6 seconds whose text has letters and
punctuation only:

```
python examples/datasets/make_ljspeech_voice.py
```

They go to `examples/datasets/ljspeech`, where the graph looks. In an installed
Engine, run it from the folder that holds `examples`.

## What to expect

One training on an NVIDIA GTX 1050 Ti (4 GB), Data Split and Data Loader as in
the graph: 4,823 recordings in Train, 101 in Validation, 100 in Test.

| Epoch | Loss in Train | Loss in Validation |
| --- | --- | --- |
| 1 | 1.865 | 1.244 |
| 5 | 0.900 | 0.864 |
| 10 | 0.807 | 0.805 |
| 20 | 0.733 | 0.773 |
| 23, the best | 0.720 | 0.769 |
| 30 | 0.705 | 0.772 |

The loss is the sum of the four, each times its weight. Do not expect it near 0:
the same sentence can be said in many ways, and the text does not tell which.

An epoch takes about 5 minutes, and the card needs 3.2 GB. **Speak** makes a
sentence of 2.1 s in 0.2 s on that card, the first one in 0.8 s.

What was heard, in sentences that are not in the data:

- "The children went to the school in the morning." is understood word for word
  by a speech recogniser, and by ear.
- The voice is recognisable and soft: consonants are less sharp than in the
  recordings, and there is some metallic buzz.
- With **Pitch** in Speak at -6, -4, -2, 2, 4, 6 and 12 semitones, the sound's
  measured pitch moved by -5.5, -3.9, -1.8, 2.5, 4.4, 6.4 and 12.3. At -12 the
  voice breaks up.

The recordings' pitch is worth having: the same graph without the pitch nodes,
trained for 12 epochs, had a Mel loss of 0.403 on the Test recordings, and with
them 0.366 (each with the recordings' own timing and pitch).

## Limits

- One voice, English, sentences of up to about 6 seconds. Type longer texts one
  sentence at a time.
- It knows letters and `, . ; : ? ! ' -` only. Write numbers and abbreviations
  as words.
- The sound is Griffin-Lim's. It is a voice to follow, not one to mistake for a
  person.
