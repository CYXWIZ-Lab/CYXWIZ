---
title: Train on audio
description: Load a folder of recordings, say where their labels are, and set the sample rate and length every clip gets before its features are made.
type: how-to
area: training
audience: user
status: experimental
since: 1.0.8
owner: training
last_reviewed: 2026-12-13
related:
  - ../../main-window/data-input-formats.md
  - ../data-studio/split-images-and-audio.md
  - ../../tutorials/audio-classification.md
  - ../../reference/nodes/categories/audio.md
redirect_from: []
---

Use this when you have a folder of recordings, each with a class or a
number to predict. For a first run on a ready dataset, follow the lesson
[Classify audio](../../tutorials/audio-classification.md).

## Before you start

The recordings are files of these types, in one folder:

| Type | Extensions |
| --- | --- |
| WAV | `.wav` |
| FLAC | `.flac` |
| Ogg Vorbis and Ogg Opus | `.ogg`, `.oga`, `.opus` |
| AIFF | `.aiff`, `.aif` |
| MP3 | `.mp3` |

The same list holds for class folders, a labels CSV and the dialog's scan.
M4A, AAC and WMA files are not read: convert them first. Folder, file and
class names can use any language's letters.

## Load the recordings

1. Add a **Data Input** node and double-click it.
2. On **Source**, set **File or folder** to the folder. **Detected** names
   the class folders and counts the audio files.
3. Under **Labels from**, choose where the labels are:
   - **Class folders**: each folder inside is a class, and every recording
     under it, at any depth, belongs to it.
   - **Flat folder + labels CSV**: a CSV with a column of file names and a
     column of labels. See [Name files in a labels
     CSV](#name-files-in-a-labels-csv).
4. Set **Sample rate**. A clip recorded at another rate is resampled to it
   on the training device; sound above half the new rate is removed, not
   folded back into lower pitches.
5. Set **Length**, in seconds. A longer clip keeps its beginning and a
   shorter one is padded with silence. Only the part that is used is read
   from the file, so a folder of hour-long recordings costs no more memory
   than one of short clips.
6. Select **OK**. Every recording is decoded once, to find out whether it can
   be used, and the dialog says how many it loaded and how many it leaves
   out. Applying the same files again decodes none of them.

Several channels are averaged into one. The classes are numbered in the order
of their names (`2` before `10`), the same for class folders and a labels CSV.

Next, add a **Mel Spectrogram**, **Spectrogram** or **MFCC** node after the
Data Loader: it turns the sound into the features the model reads. A compile
without one is refused, and its message offers to add one.

## What the model reads

The feature node cuts each clip into frames of **n_fft** samples,
**hop_length** samples apart, and measures what every frame holds:

| Node | Values in a frame (its bins) |
| --- | --- |
| **Spectrogram** | `n_fft / 2 + 1` magnitudes, one per frequency |
| **Mel Spectrogram** | `n_mels` mel band energies, as natural logarithms |
| **MFCC** | `n_mfcc` cepstral coefficients, the cosine transform of the log mel energies |

The results are torchaudio's for the same settings: a periodic Hann window,
each end of the clip mirrored by `n_fft / 2` samples so that a frame is
centred on every hop, magnitudes (torchaudio's `power=1`) and the HTK mel
scale. Each clip is then brought to mean 0 and standard deviation 1.

The clips of a batch go to the training device once, as sound; resampling and
the features are computed there, on the GPU when you train on one.

A clip reaches the model as `[frames, bins]`, one frame after another, with
`1 + samples / hop_length` frames. Choose the first layer to suit:

- **Flatten**, then **Dense**: every value of the clip as one row. A Dense or
  a Batch Norm without a Flatten before it is refused.
- **LSTM**, **GRU**, **RNN** or a **Transformer Encoder**: one frame per step.
  A Transformer Encoder's `d_model` is the number of bins.
- **Conv1D**: along the frames, with a channel for each bin.
- **Reshape** to `frames,bins,1`, then **Conv2D**: the features as a picture.

**Compile** shows the size under **input per sample** once the recordings are
loaded.

## Name files in a labels CSV

The columns are found by name (`filename`, `file`, `path`, `id` and the like;
`label`, `class`, `category`, `target` and the like), or type them in **File
name column** and **Label column**. The separator is a comma, a semicolon or
a tab.

A row names its file in one of these ways, tried in this order:

1. The path inside the audio folder: `speakerA/0001.wav`.
2. The same path without its extension: `speakerA/0001`.
3. The file's name alone, with or without its extension, wherever it is in
   the folder: `0001.wav`.

A name that fits several files is refused, so a label never goes to the
wrong recording. A row whose file is not there, or without a name or a
label, is left out and counted.

## See what was left out

A recording is left out of training, validation and test when it cannot be
decoded to its end, is empty, holds fewer frames than its header says, holds
values that are not numbers, is of a type that is not read (M4A, AAC, WMA),
or is at a rate that cannot be taken to the sample rate.

1. In the Data Input dialog, open **Audit**.
2. Read **unusable_audio_files**: how many recordings are left out, and the
   first five with the reason. The log lists all of them at Debug level.

They are taken out before the Data Split, so the parts and the batches keep
their sizes. A class without one usable recording is refused.

**silent_audio_files** counts the recordings that hold only silence, or
almost (below -60 dBFS). Silence is data: they are used as they are.

## Change the recordings

Training reads the recordings as they were when you applied the Data Input.
When a file or a class folder was added, removed or changed since, or a label
in the CSV, **Train** and **Run Test** stop and name the change: open the
**Data Input** and select **Apply**.

## Decode faster

Recordings are decoded for every batch, on the CPU. Set **num_workers** on the Data
Loader to use that many threads for it; they are kept for the whole run.
The batches are the same whatever the number.

## If something goes wrong

**"row(s) fit more than one audio file"**: the labels CSV gives a name that
several files have. The message lists them. Write each file's path inside
the audio folder in the CSV.

**"the file name column '...' is not in the header"**: the column typed in
the dialog is not in the CSV. The message lists the columns it has. Clear
the field to have the column found by name.

**"the recordings in '...' are not those that were loaded"**: see [Change the
recordings](#change-the-recordings).

**"none of the ... recordings can be used"**: every file failed the check. The
message gives the first one's reason.

**"no audio file"**: the folder holds none of the types in the table, or
holds its recordings directly while **Labels from** is **Class folders**.

**"a clip is ... samples long ... and n_fft ... needs more than ..."**: the
clips are no longer than half of **n_fft**, so there is nothing to mirror past
their ends. Set a longer **Length** on the Data Input, or a smaller **n_fft**
on the feature node.

**"needs a filter of ... values"**: the clip's rate and the sample rate
share only a small common divisor (44,100 and 16,001 Hz). Set a usual sample
rate, such as 16,000 Hz.

## Related

- [Split images and audio](../data-studio/split-images-and-audio.md)
- [Data Input formats](../../main-window/data-input-formats.md)
- [Audio nodes](../../reference/nodes/categories/audio.md)
