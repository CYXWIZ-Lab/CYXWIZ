---
title: Bring data into Data Studio
description: Add a Data Input node from Data Studio's Bring in job, see what each one loaded, and read the index table of images or recordings.
type: how-to
area: data-studio
audience: user
status: stable
since: 1.0.7
owner: data-studio
last_reviewed: 2027-01-02
related:
  - overview.md
  - explore.md
  - download-a-dataset.md
  - ../../main-window/data-input-dialog.md
---

Data reaches a graph only through a **Data Input** node. The **Bring in**
job of Data Studio adds those nodes and lists what each one loaded.

## Add a Data Input

1. In **Data Studio**, click the **Bring in** job.
2. Click **Add Data Input...**. The Engine adds a Data Input node to the
   graph and opens its dialog.
3. In the dialog, pick the file or folder, its format and the preview, then
   click **Apply**. See [The Data Input dialog](../../main-window/data-input-dialog.md).

The node is now listed in the job's table and in the rail's **Data
Inputs**.

When the data is published on Kaggle or Hugging Face, the same dialog
downloads it into the project: see [Download a dataset from Kaggle or Hugging
Face](download-a-dataset.md).

## Read the Data Inputs table

The table lists the graph's Data Input nodes:

| Column | What it shows |
| --- | --- |
| Node | The Data Input's name |
| File | Its file as written in the graph |
| Size | Rows x columns, once loaded |
| State | *loaded*, *not loaded*, or *failed* with the error on hover |
| Actions | **Open dialog** opens the node's dialog on the canvas; **Explore** opens a loaded one in Explore > Profile |

Where the five columns do not fit, each Data Input is listed as a block with
the same facts and links.

An image Data Input shows its folder, where its labels come from (*image
folder, labels from cat_dog.csv* or *image folder, class folders*) and the
image count (*25,000 images*).

## Image types the Engine reads

JPEG (`.jpg` `.jpeg` `.jpe`), PNG, BMP (`.bmp` `.dib`), TIFF (`.tif`
`.tiff`), WebP, GIF (its first frame), the Netpbm types (`.ppm` `.pgm`
`.pbm` `.pnm`), Sun raster (`.sr` `.ras`), Radiance HDR (`.hdr` `.pic`) and
PFM.

The same list is used everywhere: the Data Input's folder scan, the image
index, training, Explore > Samples and the asset previews. Other files in an
image folder are skipped. TGA, AVIF, HEIC, JPEG 2000, JPEG XL and EXR are
not read: convert them first.

## The image index

Loading an image dataset also builds its **index table**, one row per image,
named after the dataset with `_index` (`cat_dog_index`). It reads only each
file's header (JPEG, PNG and 16/24-bit BMP; other formats are decoded once),
on a background task, so the Data Input is loaded before the index is ready.
The 25,000 cats vs dogs images take under a second when the files are in the
system's file cache and about 30 seconds from a cold disk. The rail lists the
index under its Data Input (*indexing* while it builds).

| Column | What |
| --- | --- |
| `path` | The image file |
| `file` | Its file name |
| `label` | The class index (classes in sorted order, numbers as numbers) |
| `label_name` | The class name (the Data Input's class names when set) |
| `width`, `height` | The original size in pixels (empty when unreadable) |
| `channels` | What a decode gives: 1 grey, 3 colour, 4 with alpha |
| `bytes` | The file size |
| `readable` | `false` when the file cannot be read as an image |

Once quality is measured ([Profile > Quality](profile.md#an-image-datasets-profile)),
the index has five more columns: `blur`, `brightness`, `contrast`, `verdict`
(empty when the image passes, else its reasons, *blurry, low contrast*) and
`duplicate_of` (the file it repeats). They stay when the index is rebuilt
(renamed classes).

The index is an ordinary table: Query, the Explore views and the Table
Viewer all work on it.

```sql
SELECT label_name, COUNT(*) FROM "cat_dog_index" GROUP BY label_name
```

It is dropped when the images are unloaded and rebuilt when they are loaded
again.

## The index of recordings

Loading an audio dataset builds an index table too, one row per recording,
named after the dataset with `_index` (`spoken_digits_index`). **Apply** reads
every file once, to check it and for this table. What it found is kept in the
project's `cache/audio`, so opening the set again reads only the files that
changed, on a background task that uses a quarter of the processor's cores, at
most four. The 400 recordings of `examples/datasets/spoken_digits` take
0.04 s when nothing is kept and 0.01 s after that.

| Column | What |
| --- | --- |
| `path`, `file` | The recording's place in the set's folder, and its file name |
| `label`, `label_name` | The class index and name (a set with classes) |
| The other columns that group the recordings | The group column, and the labels file's columns with at most 200 values that repeat; for a table, its own such columns and those of type **Category**. When a labels file lists other recordings, or other labels, than at the last **Apply**, its columns are left out until the next one. |
| `text` | What is said, when the set has it |
| `seconds`, `sample_rate`, `channels` | Its length and format |
| `level_db`, `peak_db` | Its RMS level and its highest peak, in dB of full scale (empty for a recording of only silence) |
| `silence` | The share of its length that is silence at the start and the end, 0 to 1 |
| `clipped` | Samples cut off at full scale |
| `bytes` | The file size |
| `readable` | `false` when the file cannot be read as audio |
| `found` | [What the checks found](explore-recordings.md#what-is-checked), empty when nothing |
| `copy_of` | The recording it is an exact copy of |

```sql
SELECT speaker, AVG(level_db) FROM "spoken_digits_index" GROUP BY speaker
```

A table with a [Sound column in use](explore-recordings.md#the-recordings-of-a-table)
gets this index as well, of the first such column: a row per file that its rows
name. It goes when the column is turned off or the table is unloaded.

Changed in 1.0.8: the index of recordings; the image index, its quality
columns and the image types list shared by every reader.

## Related

- [The Data Studio window](overview.md)
- [Download a dataset from Kaggle or Hugging Face](download-a-dataset.md)
- [Explore a dataset](explore.md)
- [Look at an image dataset](explore-images.md)
- [Look at and listen to a set of recordings](explore-recordings.md)
- [Split images and audio](split-images-and-audio.md)
