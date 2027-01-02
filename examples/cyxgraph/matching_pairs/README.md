# Which recording says which text

**Graphs:** `matching_pairs_softmax.cyxgraph` and
`matching_pairs_sigmoid.cyxgraph`. **Guide:**
[Read the recall of matching pairs](../../../docs/user-guide/training/recall-of-matching-pairs.md).

Two small encoders learn which recording and which text belong together. The test:
given a text, find its recording among 36 the model never heard, and given a
recording, find its text. Nothing says which part of a sound is which character.
The model only learns from whole pairs.

```
Data Input -> Data Split -> Data Loader
  text --+--> Embedding -> Conv1D (3 characters)
         |      -> mean and spread -> Dense 64 ----------- A --+
         |                                                     +--> Paired Embeddings --+
  audio -|--> Mel Spectrogram -> Normalize (per bin)           |                        |
         |      -> Conv1D (5 frames) -> Conv1D (17 frames)     |                        |
         |      -> mean and spread -> Dense 64 ----------- B --+                        |
         |                                                                              |
         +-- Same item ----------------------------------------> Matching Pairs Loss <--+
                                                                          -> AdamW
```

58,176 parameters in the encoders, and the scale of the Paired Embeddings (the
Sigmoid form also has a bias). The frames and characters in brackets are what one
number of that layer has seen. Mean and spread are a Global Avg Pool with
**Statistics** set to mean + std, over each row's own length.

The two graphs differ in their **Paired Embeddings** only:

| Graph | Form | Start scale | Start bias |
| --- | --- | --- | --- |
| `matching_pairs_softmax` | Softmax, as in CLIP: each text picks its recording among those of the batch, and the other way round | 14.29 | none |
| `matching_pairs_sigmoid` | Sigmoid, as in SigLIP: each text and recording match or do not, on their own | 10 | -10 |

The start values are those of the two papers.

## The data

`examples/datasets/tiny_speech`: 360 recordings of 0.15 to 1 second at 8 kHz,
each with another text of 3 to 11 characters. **It is not speech.** No person was
recorded, so there is no licence to follow but the repository's. Each character is
one tone, hiss or silence: [the table](../speech/README.md#the-data-and-what-you-will-hear)
lists them.

The three speakers make it harder than it looks. Each has another pitch and
another speed, and the model does not hear who speaks. An `e` of `low` (384 Hz)
is nearly an `a` of `mid` (400 Hz), so one tone alone does not say its character.

The Data Split keeps 36 recordings for Validation and 36 for Test, and trains on
288.

## Run it

1. Open one of the graphs (**File > Open**, or the Asset Browser).
2. Select **Train** (F5). It loads the recordings and runs 60 epochs of 9
   batches, and does not stop early. It takes about half a minute on a laptop
   processor (Intel Core i5-8250U).
3. Watch **Validation mean recall** in the Training Dashboard. The best epoch is
   the one with the highest.
4. Select **Run Test** for the recalls over the 36 recordings kept for it.
5. Do the same with the other graph and compare the two mean recalls.

## What to expect

[Read the recall of matching pairs](../../../docs/user-guide/training/recall-of-matching-pairs.md)
explains the numbers. Read them beside two others.

**Luck.** Among 36 rows it gives a mean recall of 14.8 %.

**Length.** A longer text takes longer to say. A search that knows nothing but the
number of characters and the seconds already does better than luck, so a model has
to beat this one before you can say that it heard the characters:

| Over the 36 Test recordings | Recall@1 | Recall@5 | Recall@10 | Mean recall |
| --- | --- | --- | --- | --- |
| Luck, either way | 2.8 % | 13.9 % | 27.8 % | 14.8 % |
| Length alone, text to audio | 9.7 % | 28.0 % | 45.8 % | |
| Length alone, audio to text | 9.4 % | 43.1 % | 57.3 % | |
| Length alone, both ways | | | | **32.2 %** |

Counted so: a straight line through the 288 Train rows gives the seconds a text
should take, the nearest recordings come first, and equally near ones count as
drawn blindly.

The trained graphs, each from three seeds of the Data Loader (the model and its
batches; 7 is the graphs' own). Recalls are of Test, with the weights of the best
Validation epoch, and the scale and the bias are of the same weights:

| Start | Seed | Mean recall | Text to audio @1 / @5 / @10 | Audio to text @1 / @5 / @10 | Best epoch | Scale | Bias |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Softmax | 7 | 94.9 % | 80.6 / 100.0 / 100.0 % | 88.9 / 100.0 / 100.0 % | 59 | 25.6 | |
| Softmax | 1 | 99.5 % | 100.0 / 100.0 / 100.0 % | 97.2 / 100.0 / 100.0 % | 59 | 25.3 | |
| Softmax | 2 | 96.3 % | 88.9 / 100.0 / 100.0 % | 88.9 / 100.0 / 100.0 % | 60 | 23.9 | |
| Sigmoid, bias from -10 | 7 | 97.2 % | 91.7 / 100.0 / 100.0 % | 91.7 / 100.0 / 100.0 % | 25 | 13.3 | -9.89 |
| Sigmoid, bias from -10 | 1 | 97.7 % | 91.7 / 100.0 / 100.0 % | 94.4 / 100.0 / 100.0 % | 19 | 12.6 | -9.89 |
| Sigmoid, bias from -10 | 2 | 98.1 % | 94.4 / 100.0 / 100.0 % | 94.4 / 100.0 / 100.0 % | 32 | 14.0 | -9.93 |
| Sigmoid, bias from -3.43 | 7 | 94.4 % | 86.1 / 100.0 / 100.0 % | 80.6 / 100.0 / 100.0 % | 57 | 20.8 | -3.78 |
| Sigmoid, bias from -3.43 | 1 | 96.3 % | 88.9 / 100.0 / 100.0 % | 88.9 / 100.0 / 100.0 % | 34 | 15.4 | -3.66 |
| Sigmoid, bias from -3.43 | 2 | 94.9 % | 88.9 / 100.0 / 100.0 % | 80.6 / 100.0 / 100.0 % | 33 | 15.5 | -3.64 |

Every start does far better than length alone, and always has the right one among
its first five of 36. They differ only in how often it comes first.

**Neither form wins on these made-up sounds.** The three seeds average 96.9 % for
Softmax, 97.7 % for Sigmoid from -10 and 95.2 % for Sigmoid from -3.43, and Softmax
alone moves by 4.6 points from one seed to another. Sigmoid has its best epoch
earlier in every run, at 19 to 57 of 60 against 59 or 60. On
[a real voice](#a-real-voice) the difference is larger.

The last three rows are the Sigmoid graph with another **Start bias**. The papers
start at -10 for batches of thousands of pairs, where almost every pair is wrong.
In a batch of 32, one of 32 is right, and a model that knows nothing should say
so: that is a bias of -ln(31) = -3.43. It did not help here. An optimizer such as
AdamW moves a weight by about the learning rate a step at most, so in the 540 steps
of this run a bias can move by about 1. It moved by 0.1 to 0.4 before the best
epoch: a bias stays near where it starts.

Do not read much into a few points. One recording is 2.8 points of a recall@1, and
another 36 recordings are another test: over a thousand random choices of 36, the
length search alone moved by 4.4 points (one standard deviation).

## Limits

- 288 pairs are very little. CLIP learned from 400 million.
- The recordings are made by a rule, without noise. The numbers say that the graph
  and the loss work, not how well such a model does on people.
- The encoders were made for sounds of up to a second. Each number of the audio
  encoder has seen 17 frames, about a quarter of a second, and the mean and the
  spread forget where in the recording it was. Two long texts with the same pieces
  in another order look alike.
- The rows of a batch are each other's wrong answers, so the batch size is part of
  the task: here a row is told from 31 others at a time.

## Try

- **Batch size** 64 or 16 on the Data Loader: a harder or an easier task a step,
  with fewer or more steps.
- The **Start bias** of the Sigmoid graph, or its **Start scale**.
- Wire the **speaker** into the text side: an Embedding of 3 rows, joined to the
  text's row with a Concatenate before **Text row**. Its recall then says what
  knowing the voice is worth.
- Other pairs: anything with a table of recordings and their texts
  ([Load recordings with their text](../../../docs/user-guide/training/speech-data.md)).

### A real voice

LJSpeech (public domain) is one woman reading: 5,024 recordings with their text,
5.9 hours. Its script fetches 2.7 GB and keeps 1 GB:

```bash
python examples/datasets/make_ljspeech_voice.py
```

1. Double-click **Tiny speech** and choose
   `examples/datasets/ljspeech/utterances.csv`. The **Sample rate** of its column
   `file` can stay at 8000: the recordings are brought to it, at telephone quality.
   Select **Apply**. The file has no speakers, and neither graph wires that pin.
2. Set **Epochs** to 40 on the Data Loader and select **Train**. An epoch has 126
   batches, and the split keeps 502 recordings for Test, so luck gives a mean
   recall of 1.1 %, and the lengths alone 5.6 %.

Both graphs, otherwise as they are, from three seeds of the Data Loader on an Intel
Iris Xe (OpenCL), about 20 seconds an epoch:

| Start | Seed | Mean recall | Text to audio @1 / @5 / @10 | Audio to text @1 / @5 / @10 | Best epoch | Scale | Bias |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Softmax | 7 | 88.4 % | 74.7 / 92.8 / 97.0 % | 76.3 / 92.8 / 96.8 % | 40 | 59.5 | |
| Softmax | 1 | 89.2 % | 75.1 / 95.0 / 97.2 % | 77.3 / 93.8 / 96.8 % | 40 | 59.0 | |
| Softmax | 2 | 84.7 % | 68.7 / 90.4 / 95.4 % | 69.5 / 89.6 / 94.2 % | 38 | 56.1 | |
| Sigmoid, bias from -10 | 7 | 92.9 % | 83.1 / 97.0 / 98.4 % | 83.7 / 96.6 / 98.4 % | 39 | 22.6 | -12.5 |
| Sigmoid, bias from -10 | 1 | 92.9 % | 83.1 / 96.4 / 98.4 % | 85.1 / 96.4 / 98.2 % | 39 | 22.9 | -12.6 |
| Sigmoid, bias from -10 | 2 | 88.8 % | 75.1 / 94.2 / 97.0 % | 75.1 / 93.8 / 97.6 % | 40 | 21.8 | -12.4 |
| Sigmoid, bias from -3.43 | 7 | 87.3 % | 73.5 / 92.4 / 95.6 % | 71.9 / 93.4 / 96.6 % | 40 | 31.9 | -6.1 |
| Sigmoid, bias from -3.43 | 1 | 89.3 % | 75.5 / 94.6 / 98.6 % | 75.5 / 95.0 / 96.8 % | 40 | 34.1 | -6.1 |
| Sigmoid, bias from -3.43 | 2 | 87.1 % | 71.7 / 92.6 / 96.0 % | 72.3 / 93.2 / 96.8 % | 38 | 32.2 | -6.0 |

**Here Sigmoid from -10 wins**, by about 4 points over Softmax with each seed (91.5 %
against 87.4 % on average), and it is the default of a new **Paired Embeddings**.
Sigmoid from -3.43 averages 87.9 %. All were still getting better at the end, and
the batches had 32 rows: with more epochs or larger batches the order can change.

It is one voice, and the encoders were made for one-second sounds. A sentence has
room for a larger audio encoder: more Conv1D layers with a larger **Dilation**, or a
GRU.
