---
title: Prepare recordings with a recipe
description: See, hear, set, add, move and remove the steps of an audio graph in Data Studio's Prepare job, on a recording of your own set.
type: how-to
area: data-studio
audience: user
status: experimental
since: 1.0.8
owner: data-studio
last_reviewed: 2027-01-02
related:
  - explore-recordings.md
  - profile.md
  - image-recipe.md
  - ../training/audio.md
  - ../../main-window/row-filter-dialog.md
---

**Prepare** in Data Studio shows the **Recipe** of a graph that reads
recordings: each step between its Data Input and its model, on a recording of
your set, with its wave or its Mel picture and a **Play** button. A step is a
node of the graph. The page keeps no list of its own, so what you change here
changes on the canvas, and the other way round.

Open a graph with a [set of recordings](explore-recordings.md) and select
**Prepare**. `examples/cyxgraph/audio/test_15_sound_recipe.cyxgraph` has a
recipe to try.

A table with a [column of recordings](explore-recordings.md#the-recordings-of-a-table)
has steps of its own as well: **Table steps** and **Recordings of** *column*, at
the top of the page, show the one or the other. The second shows the steps behind
the column's pin of the Data Loader. Two things differ there: an **Audio
Augmentation** has no place, and a filter is a table step, on the table's own
columns.

## The three groups

| Group | Its steps | When they run |
| --- | --- | --- |
| **Once, before training** | First each **Row Filter**, which says which recordings are used at all. Then **Voice Activity**, **Even Out the Level**, the feature node (Mel Spectrogram, MFCC, ...) and **Pitch**. | Once for every recording of every part. The result is kept in `cache/audio`. |
| **Each batch, training recordings only** | **Audio Augmentation** | Drawn again every time |
| **Last** | **Normalize** | On the training device with each batch |

When the Audio Augmentation changes the sound itself (gain, noise, rooms), or
the clips are cut at random, the features are made with each batch. The feature
node is then in **Last**, before Normalize.

## Read a row

A row shows the step's name, its settings in short, what it does to the set
(*103 recordings get shorter*), and the sound after it. **Play** plays that
sound. The Audio Augmentation shows several draws, since training never hears
the same one twice. Normalize shows the features it reads, before it scales
them. **Next sample** takes the next recording.

The pictures and sounds are made by the code that trains, in the background.

**Hear the difference**, beside the steps, plays the recording *as it is* and
*as the model hears it*, and shows its features before and after. The buttons
at its top pick recordings of different speakers or classes, so you can compare
a quiet one with a loud one.

## Leave recordings out by a condition

1. Under **Once, before training**, select **+ Add a step** > **Filter**.
2. Choose one, or **A condition of your own...**:

| Choice | The condition |
| --- | --- |
| **Leave out the quiet ones** | `"level_db" >= -35` |
| **Leave out those with a long silence** | `"silence" <= 0.3` |
| **Leave out the very short ones** | `"seconds" >= 0.2` |
| **Leave out the clipped ones** | `"clipped" = 0` |
| **Leave out exact copies** | `"copy_of" IS EMPTY` |

The new node is a [Row Filter](../../main-window/row-filter-dialog.md) between
the Data Input and the Data Split. It reads the set's
[index](bring-in-data.md#the-index-of-recordings): `path`, `label_name`,
`seconds`, `level_db`, `peak_db`, `silence` (0 to 1), `clipped`, `copy_of` and
the other columns of your labels file, such as `speaker`. A condition of your
own can use all of them: `"speaker" <> 'theo'`.

The row says how many recordings the filter left out, and of how many. In
`examples/datasets/spoken_digits`, **Leave out the quiet ones** takes 100 of
400, all of the speaker theo: 300 stay, and the model never hears that voice.
Raising them with **Even Out the Level** keeps them.

The files stay on disk and in the prepared set, so changing a filter prepares
nothing again.

## Leave one recording out by its name

In **Explore > Samples**, pick a recording and select **Leave it out**. To take
several, hold Ctrl and click each, then **Leave these N out**. The graph gets a
Row Filter named *Leave out* that lists their names inside the set's folder:

```text
"path" NOT IN ('1/1_theo_2.wav', '3/3_lucas_0.wav')
```

A name stays right when you add recordings to the set or take some away. **Use
it again** takes a name off the list.

## Even out the level

**+ Add a step** > **Even Out the Level** gives each recording one gain, so
that all of them reach the same level. See
[Even out the level](../training/audio.md#even-out-the-level) for its settings.

## From a finding to a step

**Explore > Profile** lists what was found in the set. **Fix in Prepare** beside
a finding opens the recipe with a **To fix** card: the finding, and the steps
that help. Nothing is added until you select one.

| Finding | Steps that are offered |
| --- | --- |
| Quiet | **Even Out the Level**, or a filter |
| Long silence | **Voice Activity**, or a filter |
| Clipped, exact copies | A filter |

A step the graph has already is named instead, with **Show its settings**.

## Move a step

Drag a row by its handle. A line shows where it lands, and a move that cannot
work says why while you drag:

- Voice Activity and Even Out the Level can change places. The level is then
  measured before or after the silence is out.
- Both stay before the Audio Augmentation and the feature node, because they
  read whole recordings.
- The feature node, Pitch and Normalize have one place.
- A filter stays before the steps that change recordings.

Ctrl+Z on the canvas undoes a move, an added step and a removed one.

## If something goes wrong

**"The graph has one: ..."** on a grey entry of **+ Add a step**: a run has one
place for that step. Change the settings of the one in the graph.

**"Wire the recordings to the model first, from a Data Loader"**: the steps
read what the Data Loader gives. Connect the Data Input, the Data Split and the
Data Loader first.

**"the set has no column 'speaker'"** on a filter: the columns of a labels file
are there while it is the file that was loaded. If you changed it, open the Data
Input and select **Apply**. Otherwise look for the name in the filter's list of
columns.

**The page says why it shows no steps**, for example that the set is not
loaded: open the Data Input and select **Apply**.

## Related

- [Look at and listen to a set of recordings](explore-recordings.md)
- [The profile of a set of recordings](profile.md#an-audio-datasets-profile)
- [Train on audio](../training/audio.md)
- [Prepare images with the recipe](image-recipe.md)
- [Row Filter dialog](../../main-window/row-filter-dialog.md)
