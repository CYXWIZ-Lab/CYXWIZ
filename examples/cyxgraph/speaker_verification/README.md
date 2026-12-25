# Tell people apart by voice

**Graph:** `speaker_verification.cyxgraph`. **Guide:**
[Tell people apart by voice](../../../docs/user-guide/training/tell-people-apart-by-voice.md).

A small model that says whether two recordings are the same person, also for
people it never heard. It turns three seconds of speech into 128 numbers, the
**voice**; recordings of one person point the same way. **Tools > Compare
Voices** then compares any two.

```
Data Input -> Data Split (whole classes) -> Data Loader -> Audio Augmentation
  -> Mel Spectrogram (64 bands) -> Normalize (per clip)
  -> 3 x [Conv1D 128 -> ReLU -> Batch Norm -> Squeeze-Excitation]   (dilation 1, 2, 3)
  -> Conv1D 256 -> ReLU -> Attentive Pool -> Batch Norm
  -> Dense 128 "Voice" --+--> Cosine Dense "People" -> Angular Margin Loss -> Adam
                         +--> Pair Metrics (every pair, cosine)
```

@PARAMETERS@ parameters. The layers after **Voice** name the people in Train
and are needed for the training only.

## The data

Mini LibriSpeech ([openslr.org/31](https://www.openslr.org/31), CC BY 4.0): 54
people who read books aloud, 2,608 clips of 1.5 to 32 seconds, 7.3 hours in
all, 16 kHz. The clips are not in the repository. This downloads them (440 MB),
checks them and writes one folder per person:

```
python examples/datasets/make_librispeech_voices.py
```

They go to `examples/datasets/librispeech_voices`, where the graph looks. In
an installed Engine, run it from the folder that holds `examples`.

The **Data Split** keeps whole people apart: @PEOPLE_TRAIN@ in Train,
@PEOPLE_VAL@ in Validation and @PEOPLE_TEST@ in Test. No clip of a Test person
is ever trained on, so the figures below are about people the model never
heard.

Fewer than 100 people is little, and Compile says so: published models learn
from thousands. Take this one as a start, not as a model to rely on.

## Run it

1. Run the script above.
2. Open the graph (**File > Open**, or the Asset Browser).
3. Load the recordings: double-click **Voices** and select **OK**.
4. Select **Train** (F5). It runs up to 30 epochs of @BATCHES@ batches, and
   stops early after 10 epochs without a lower equal error rate. Each epoch
   hears another three seconds of every long clip.
5. Open **Tools > Compare Voices**. It loads the model just trained, with the
   threshold of its Test.
6. **Add...** a clip or more of one Test person under **Voice 1**, **Choose...**
   another clip under **Voice 2**, and select **Compare**.

The people in Test with the graph's seed: @TEST_PEOPLE@.

## What to expect

The **equal error rate** is the share of wrong answers where both mistakes, two
people taken for one and one person taken for two, are equally frequent: 0 % is
perfect, 50 % is chance.

| Seeds of the Data Loader (model and batches) | Equal error rate in Test | Threshold | Best epoch |
| --- | --- | --- | --- |
| 7, the graph's own | @EER_7@ | @THRESHOLD_7@ | @EPOCH_7@ |
| @SEEDS@ | @EER_RANGE@ | @THRESHOLD_RANGE@ | @EPOCH_RANGE@ |

| | Time for an epoch | Memory of the card |
| --- | --- | --- |
| NVIDIA GTX 1050 Ti, 4 GB | @TIME_GPU@ | @MEMORY_GPU@ |
| Processor | @TIME_CPU@ | |

The Test part has few people, so one who sounds like another moves the rate a
lot. Another **Seed** of the Data Split tests other people:
@EER_OTHER_SPLITS@.

## Limits

- The people read English books in quiet rooms. Telephones, noise, other
  languages and a shout were never heard.
- A comparison is **not proof of who someone is**. A recording can be played
  back or made by a machine, and this model does not notice.
- A voice is personal. Ask people before you record or compare theirs; many
  countries have laws about it.

## Try

- Your own voices: a folder per person with ten clips or more of each, and the
  **Data Input** pointed at the folder that holds them. Nothing else changes:
  the Cosine Dense counts the people in Train.
- **Audio Augmentation**: wire noises and rooms to it
  ([Vary recordings while training](../audio/test_14_noise_and_rooms.md)) for
  recordings that are not made in a quiet room.
- **Margin** 0 on the Angular Margin Loss is plain cross entropy. Compare the
  equal error rates.
- **Embedding Output** on **Voice** writes the numbers of every clip to a file,
  to plot or to search in.
- With PyTorch chosen as the framework, **Code > Save as .py** writes the same
  model and loss.
