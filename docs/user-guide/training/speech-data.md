---
title: Load recordings with their text
description: Load a table of recordings and the text spoken in each, with a speaker and durations, check every row, and see what this build does with it.
type: how-to
area: training
audience: user
status: experimental
since: 1.0.8
owner: training
last_reviewed: 2026-12-16
related:
  - audio.md
  - ../../main-window/data-input-dialog.md
  - ../data-studio/split-images-and-audio.md
redirect_from: []
---

Use this when you have recordings and the text spoken in each one: a
speech-recognition or text-to-speech dataset such as LJSpeech. The Data
Input reads it as **Paired speech** and checks every row. This build loads
and checks paired speech; it cannot train a graph on it yet. Compile says
so: *A paired speech Data Input gives text, speaker and audio together;
this build cannot train a graph on it yet*. To train on recordings with a
class, see [Train on audio](audio.md).

## Before you start

The text is in a table file (CSV, TSV or a pipe-separated file) saved as
UTF-8. Each row names one recording and its text. The recordings are
files of the types [Train on audio](audio.md#before-you-start) lists, in
the table's folder or below it.

| Column | Found by these names when you pick none | Needed |
| --- | --- | --- |
| Audio | `filename`, `file_name`, `file`, `path`, `audio_path`, `audio_file`, `audio`, `wav`, `id`, `name`, `call_id`, `clip_id`, `utterance_id`; else the first column | Yes |
| Text | `text`, `transcript`, `transcription`, `normalized_text`, `sentence` | Yes |
| Speaker | `speaker`, `speaker_id`, `voice` | No |
| Durations | `durations` | Only with **From a column** |
| Group | only when you pick it | No |

Names are matched in any case. A recording's cell is its path relative to
the table's folder, with or without its extension. A bare name is found
anywhere below the folder when exactly one file has it.

`examples/datasets/spoken_digits/utterances.csv` is a paired speech file:
400 spoken digits with the columns `file`, `label`, `text` and `speaker`.

## Load the file

1. Add a **Data Input** node and double-click it.
2. On **Source**, set **File or folder** to the table file.
3. Under **2. Use the rows as**, choose **Paired speech**.
4. Under **Reading the file**, check **Delimiter** (**From the file** takes
   the most common of comma, semicolon, tab and pipe on the first line),
   **First row is the header**, and whether a cell in double quotes may
   hold the delimiter.
5. Under **Columns**, check **Audio**, **Text**, **Speaker** and **Group**.
   Each picker lists the file's own columns. Without a header they are
   *column 1*, *column 2*, ..., each with its cell from the first row. A
   column found by its name reads *(by its name)*. A saved column that the
   file no longer has is marked in red.
6. Under **Durations**, choose **Align in the Engine** or **From a
   column**. See [Durations](#durations).
7. Under **Text into tokens**, set **Lower case**. The tokenizer is
   **Characters**: each character of the text is one token.
8. Set **Sample rate**. Every recording is read whole at this rate, as
   mono.
9. Select **Apply**. The rows are read and each recording is opened in the
   background; **Stop** ends it and keeps the set loaded before. The
   dialog then reads *Checked: N of M rows usable*, and under it the usable
   rows' utterances, speakers, seconds of audio and sample rate.
   Everything the dialog shows about the loaded rows is as they were read.
   When you change a setting they were read with (the file, a column, the
   durations, the delimiter, header or quotes, **Lower case** or the sample
   rate), a line says *Settings changed since these rows were read: Apply
   reads them again.*

## What Apply checks

A row that fails a check is left out, and **Audit** lists it with its line
number. The **Checked** table counts each reason; hover over a count to
see the first row it left out (*The first: ...*).

| Check | A row is left out when |
| --- | --- |
| **Missing or unreadable audio** | The file is not in the table's folder, does not decode, or cannot be resampled to the sample rate |
| **Empty text** | Its text cell is empty |
| **Rows that cannot be read** | It is not UTF-8 text, has more or fewer fields than the header, or names no audio file |
| **No speaker** | A speaker column is read and its cell is empty |
| **No group** | A group column is picked and its cell is empty |
| **Durations** | Its durations are not whole numbers of 0 or more, or not one per character |
| **Listed again** | An earlier line names the same file with the same cells |

The whole file is refused, with the reason, when it is UTF-16, has no text
column, names one recording twice with another text, speaker, group or
durations, or has a row that fits more than one audio file. A quoted field over several lines is not read: the row then has
too few fields.

## Durations

Durations say how many Mel frames each character of the text lasts.

- **Align in the Engine**: nothing is read from the file. Each
  character's frames are to be found by alignment while training.
- **From a column**: the column holds one whole number per character,
  separated by spaces. A row's numbers must add up to its recording's Mel
  frames, within 2.

The dialog says under both choices that this build cannot train a graph
on paired speech yet.

## Read LJSpeech

LJSpeech's `metadata.csv` has no header line, separates its cells with
`|`, and has quotes inside its texts that are ordinary text. Its first
cell is an id such as `LJ001-0001`, the second the text, the third the
normalized text. Its texts hold commas, so **From the file** can read
commas.

1. Download LJSpeech 1.1 from its site and unpack it; `metadata.csv` and
   the `wavs` folder stay side by side.
2. Set **File or folder** to `metadata.csv` and choose **Paired speech**.
3. A line names the file's shape: *This looks like LJSpeech's
   metadata.csv*. Select **Use these settings**. The delimiter becomes
   **Pipe**, the header and quotes are turned off, **Audio** is *column 1*
   and **Text** is *column 3*. Nothing changes until you select it.
4. Select **Apply**. Each id finds `wavs/<id>.wav` by its bare name.

## Text, speakers and parts

- **Vocabulary**: the characters the usable texts hold, plus padding,
  unknown, start and end, and the shortest and longest text. Hover to see
  the characters by count. The model's vocabulary is fitted on the Train
  rows when training starts; a character only in Validation or Test is
  read as unknown.
- **Lower case** lowers each character to one character, so the count of
  characters never changes.
- **Speakers**: a chip per speaker of the usable rows, in name order, with
  its rows and seconds. When training starts, the Train rows' speakers get
  ids in this order; a speaker only in Validation or Test has none.
- **Parts**: with a Data Split after the input, the rows and speakers each
  part gets, by the split's ratios and seed, and the speakers and
  characters of Validation and Test that the Train rows do not have. Pick
  the speaker column as **Group** to test on voices never heard in
  training.
- **Mel targets**: the Mel Spectrogram after the input, with **Show on
  canvas**, and the frames each recording gives. Without one, **Add a Mel
  Spectrogram** adds it.

**First rows** shows the file's first rows; after Apply, each recording's
length, or why it is left out. The **Preview** tab shows more of them.

## The node's pins

A paired speech Data Input has four pins after **Dataset**, in this order;
hover a pin for what it carries:

| Pin | Carries |
| --- | --- |
| **text** | The transcript's character ids, one row per recording, 0 after each row's text, with each row's length |
| **speaker** | The speaker's number in the Train rows' map |
| **audio** | The recording's features from the feature node, 0 after each row's frames, with each row's frames |
| **durations** | Mel frames per character, from the durations column |

The four pins are there whatever the column settings: a setting never
removes a pin, so it never removes a link. **Dataset** still goes to the
Data Split, and the Data Loader still gives the batch size, epochs and
shuffling. Switching the node to another kind of data removes the four pins
and their links. Each removed link is named under the data strip and in the
log ("Removed the link 'Speech' text -> 'Embed' Input (link #12): 'Speech'
no longer gives paired speech"), and **Undo** (Ctrl+Z) puts back the setting,
the pins and the links. A graph cannot train from these pins yet.

## Where else it shows

- The data strip above the tabs counts *recordings with text*, no classes.
- **Properties** lists the columns, the durations, **Lower case**, and
  *Training: not yet*.
- Data Studio's **Sources** shows *N recordings with text* and *paired
  speech file*.

The settings are saved with the graph. A reopened project loads the file
again with them, also when Train loads it without opening the dialog.

## Related

- [Train on audio](audio.md)
- [Data Input dialog](../../main-window/data-input-dialog.md)
- [Split images and audio](../data-studio/split-images-and-audio.md)
