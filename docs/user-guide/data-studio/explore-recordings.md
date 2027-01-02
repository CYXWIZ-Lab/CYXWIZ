---
title: Look at and listen to a set of recordings
description: Play the recordings of an audio dataset in Explore > Samples, see their waves and Mel pictures, and find the quiet, silent, clipped and unreadable ones.
type: how-to
area: data-studio
audience: user
status: experimental
since: 1.0.8
owner: data-studio
last_reviewed: 2027-01-02
related:
  - profile.md
  - sound-recipe.md
  - split-images-and-audio.md
  - ../training/audio.md
  - ../training/speech-data.md
---

**Explore > Samples** in Data Studio shows an audio dataset as a **Grid**, a
**List** or one recording at a time in the **Viewer** (the first buttons of
its toolbar). It appears when you pick a folder of recordings, or a
[table whose rows name them](#the-recordings-of-a-table). Every fact it
shows comes from the set's [index table](bring-in-data.md#the-index-of-recordings), so the
files are read once. Until the index is ready, the page says how many files
are read.

One sound plays at a time in the whole Engine. What plays here stops when you
pick another recording or dataset, go to another view, hide Data Studio or
close the project. When the computer has no sound output, the page says so under Play.

## Find recordings

| Control | What it does |
| --- | --- |
| **Class**, **Speaker**, ... | One choice for each column that groups the recordings: the class, the group column, and any other column of the labels file with at most 200 values that repeat |
| **Part** | *train*, *validation* or *test*, as this graph's Data Split divides the set. Shown when the graph on the canvas reads the set. |
| **Sort** | Dataset order, quietest, loudest, shortest, longest, by file name, or a random order that stays the same |
| **Search** | Part of a file name, of a class or another column's value |
| The chips | The recordings a check found, with their number (see [the checks](#what-is-checked)) |

All of them hold together, in all three views. The arrows at the right turn
the pages.

## What is checked

| Chip | The recordings it shows |
| --- | --- |
| **Quiet** | Below -35 dB, measured as RMS over the whole recording (0 dB is full scale) |
| **Long silence** | More than 30 % of the length is silence at the start and the end. Silence is 35 dB or more below the loudest 10 ms of the same recording. |
| **Cannot be read** | The file is missing, damaged or of a type the Engine does not read |
| **Clipped** | Three samples or more in a row at full scale: the recording was too loud |
| **Exact copy** | The same sound, sample by sample, as a recording before it, also in another file format |
| **Empty** | A file of 0 bytes or without a sample |
| **Left out** | It can be read, but training does not use its row: no label, or listed again |

The first three always show, also at 0. A check never changes the set:
training uses a quiet recording like any other.

In the 400 recordings of `examples/datasets/spoken_digits`, 100 are quiet, all
of the speaker theo, and 58 have long silence, 48 of them of the speaker
lucas.

## Listen

- In the grid and the list, **Play** on a recording plays it, and turns into
  **Stop**.
- The space bar plays or stops the picked one. The arrow keys move the pick.
- Under a wave, click to play from that place. A line shows where it plays.

Files are read in the background, so a click never blocks the window. Of a
recording longer than a minute, the first 60 seconds are shown and played.

## Look at one recording

Click a recording: the panel at the right shows its wave, its Mel picture, a
sentence about what was found, and its facts (class and other columns,
length, level, peak, silence, format, size on disk and path). The wave is
drawn at its true level, so a quiet recording looks quiet.

The Mel picture is made with the settings of the graph's **Mel Spectrogram**
node when the graph on the canvas has one. Without one it is a plain Mel with
fine steps, and the page says so.

**Compare** says which sound is shown and played:

| Choice | The sound |
| --- | --- |
| **Original** | The file as it is |
| **Model hears** | At the Data Input's **Sample rate**, without its silence when the graph has a **Voice Activity** node, and cut or filled as **Clip length** says. A line under it names what was done. |
| **Side by side** | Both, one under the other |

The random steps of an **Audio Augmentation** and the graph's **Normalize**
are left out. With **Random window**, the middle of the recording is shown, as
validation reads it. *Model hears* needs a graph on the canvas that reads this
set.

**Open in viewer** (or Enter, or a double-click) shows it larger:

- The mouse wheel zooms into the wave and the Mel around the cursor, a drag
  moves along the recording, **- / +** and **Whole** do the same from the
  toolbar.
- The strip at the bottom shows the recordings before and after it. The arrow
  keys go to them, and Esc goes back.

**Show in folder** opens its folder. **Open the index table** opens the index
in Query. To hear recordings beside charts of the set, connect a
[Dashboard](../../reference/nodes/visualization/dashboard.md) node to its Data
Input: it has a Samples widget.

## The recordings of a table

A table whose rows name sound files, such as a `metadata.csv` with a column of
recordings and one of their text, shows them too. Its column needs the type
**Sound** and a use on the Data Input's
[Columns tab](../../main-window/data-input-dialog.md#columns-the-type-and-use-of-each-column). **Apply** reads the files
in the background, and **Samples** shows once they are read.

- Each file is there once, also when many rows name it. Its text and its other
  columns are those of the first of these rows, and **Search** finds the text too.
- The line over the recordings names the column: *12 of 12 recordings of the
  column 'audio'*. With two Sound columns in use, the first one is shown.
- **Part** is the part of the rows that name the file, and *several parts* when
  they are in more than one. With steps before the Data Split it is not shown:
  they run when training starts.
- **Model hears** takes the steps behind the column's pin of the Data Loader.
- A file is not left out here. Leave its rows out with a
  [Row Filter](../../main-window/row-filter-dialog.md) on the table's own columns.

## Leave recordings out of training

**Leave it out** takes the picked recording out of Train, Validation and Test.
To take several, hold Ctrl and click each one, or show those of one check and
select **Pick all N shown by the filter**; the button then says **Leave these N
out**. The file stays where it is: the graph on the canvas gets a
[Row Filter](sound-recipe.md#leave-one-recording-out-by-its-name) that names it,
and Ctrl+Z on the canvas undoes that. **Use it again** takes it back.

The button needs a graph on the canvas that reads this set. **Show in Prepare**
opens the recipe with the filter.

## Related

- [The profile of a set of recordings](profile.md#an-audio-datasets-profile)
- [Prepare recordings with a recipe](sound-recipe.md)
- [Look at an image dataset](explore-images.md)
- [Train on audio](../training/audio.md)
- [Load recordings with their text](../training/speech-data.md)
