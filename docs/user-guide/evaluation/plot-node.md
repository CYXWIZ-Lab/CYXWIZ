---
title: Plot data on the canvas
description: Add a Plot node at any point of a graph to see the data there, and what its status lines and Properties mean.
type: how-to
area: evaluation
audience: user
status: stable
since: 1.0.7
owner: evaluation
last_reviewed: 2026-12-09
related:
  - plotting.md
  - model-result-plots.md
  - ../../reference/nodes/categories/visualization.md
redirect_from: []
---

A **Plot** node draws the data at its place in the graph: after a Data
Input, a filter, a transform, a Preparation Recipe or an evaluation node.
It opens the same Plot window as a table does ([Plot data](plotting.md)).
The node is not a pipeline step: training skips it.

## Add a Plot node

1. On the CyxWiz Studio canvas, search **plot** (or open the
   **Visualization** group of the Nodes panel) and add a **Plot** node.
2. Connect the table you want to look at to its **Data** input:

   ```text
   Data Input (mnist_784.csv) --> Plot
   ```

3. Double-click the node (or right-click it and choose **Configure...**,
   or click **Open Plot window** in Properties). The Plot window opens with
   a header: *Data at &lt;node&gt;*, rows × columns, the read time, and
   **Refresh** (**Cancel** while it reads).
4. The first plot is picked for you: the counts of a label column (class,
   label, target or y), otherwise of a text column, otherwise a histogram
   of the first number column. Change the type, columns and labels as you
   like; they are saved in the node.

## What the node reads

- A loaded Data Input is read as it is.
- A node after it (a filter, a transform) is run on its own, with only the
  nodes above it; progress and **Cancel** are in **Background Tasks**.
- A Preparation Recipe runs as its steps, as the Data Pipeline runs it: the
  plot reads the recipe's result, and the header names its last step
  (*Data at Check: nothing admitted*).
- A loaded folder of recordings is read as the list of its files, with each
  one's class, length, level and what was found in it.
- A table kept on disk is plotted from a sample of its row groups; the
  node says *N of M rows (sample)*.
- The data itself is never saved in the graph; it is read again when the
  plot opens.

## The status lines under the node

| First line | Meaning |
| --- | --- |
| *Not connected* | Connect a table to plot it. |
| *Not available yet* | The node above cannot be plotted; the second line says why and names its input to plot instead. |
| *Not read yet* | Open the plot to read the data. |
| *Reading N%* | The nodes above are running. |
| The plot and its column ("Bar · class") | The rows and when they were read. |
| *Out of date* | A node above changed; refresh in the plot. |
| *Could not read the data* | The error is on the second line. |
| *8 images · before and after*, *25,000 images · gallery* | Pictures (see [Plot images](#plot-images)). |
| *Images not loaded* | Open the image-folder Data Input and Apply. |

## Plot images

On an image graph the node shows pictures, not a table:

- Connected to an image-folder **Data Input**, it is a **Gallery**: the
  images a page at a time with their class. In the settings at the right:
  **Per page** and **Size (px)**, **Which** (*In file order* or *Random*,
  seeded so it shows the same images each time) and **Class** with each
  class's count. A **1 to 24 of 25,000** line pages through them; click a
  picture for the full-size viewer.
- Connected to an image step (Resize, Center Crop, Image Edges, a flip and
  the other image steps), it is **Before and after**: **Images** samples
  (8 by default), each the picture entering the step beside what it makes,
  with its class, file name and size. The steps up to the node run on each
  sample, as Data Studio's Prepare runs them. A picture of more than three
  channels shows each channel on its own (*after · R, G, B*, *after ·
  channel 4 · edges*); when the picture entering the step has more, it reads
  *before · R, G, B and 1 more (hover)* and its hover shows each channel. A
  per-batch step (a flip) shows four draws, *after · Draw 1* to *Draw 4*:
  each batch draws again, so they may differ. **Other samples** reads the
  next ones; click a pair for full size with every channel and the details
  of each picture.
- With no Resize in the graph the pictures are at the image's own size,
  at most 256 px on the longest side, and the header says so.
- The header reads *Images at &lt;node&gt;*, then *8 of 25,000 images
  (sample) · 64 × 64 · read 16:42*. While the samples are read it says
  *Reading 8 images through Resize 64 and Image Edges... 3 of 8*, and each
  picture shows as it is done; **Cancel** stops it.
- Change a step (an Image Edges threshold, a crop size) and the open window
  reads the pictures again by itself, so you see the change at once; a read
  still running is stopped and started again. A closed window reads when it
  opens. The header's time is that of the pictures shown.
- If a step fails on an image, that image shows the error; the others
  still show.
- **File list (table)** shows the list of images (path, class, size) as a
  table with every table plot type. **Before and after** or **Gallery**
  in the plot-type list goes back to the pictures; while they show, the
  table types are listed but off (*Needs a table: this node gives images*).
- **Open in Data Studio › Prepare** (or **› Explore › Samples** for the
  gallery) opens the same images there. **Plot with Python (copy script)**
  copies a matplotlib script of the shown files, as they are on disk.
- Not loaded yet: *Cats_Dogs Data is not loaded: open it and Apply, then
  Refresh.*, with a button that opens the Data Input. The Plot window steps
  aside while that dialog is open and comes back when it closes.
- The status under the node reads *8 images · before and after* or
  *25,000 images · gallery*.

The first values come from **Preferences > Studio > Plot node pictures**;
each node keeps its own once you change them in its window.

## Keep the plot current

When a node above changes, the plot keeps its data and says *Out of date*;
press **Refresh** to read again. Changes beside the plot (for example a
Dense layer) do not make it out of date. An open Plot window follows Undo
and Redo. Pictures of images are the exception: an open window reads them
again by itself (see [Plot images](#plot-images)).

## What Properties shows

**Properties** shows the node's saved settings in words: the plot type,
the data (for example "grid columns V1 .. V61 (61)"), the rows, the colour
and the 3D view. **Details** shows the saved text (`plot_spec`) read-only,
with **Copy**. The settings are changed in the Plot window, not in
Properties. A Dashboard node shows its widgets and filters the same way
(`dashboard_spec`).

## If something goes wrong

- **Nodes that run only inside training cannot be plotted yet**:
  Train/Val/Test Split, DataLoader, Normalize and the layers. The window
  says so and offers **Plot its input (&lt;node&gt;)**, which connects the
  Plot node to the node before it.
- **"&lt;Data Input&gt; has no data yet: open it, choose a file or folder
  and Apply."**: the Data Input above has no file. Set one in its dialog.
- **A saved graph does not load and names an old plot node**: the old
  per-type plot nodes (Bar Chart, Line Plot, Box Plot and the other "Coming
  Soon" plot entries) are gone; the Plot window picks the type. Remove the
  named node and add a Plot node.

## Related

- [Plot data](plotting.md)
- [Plots of model results](model-result-plots.md): Plot nodes after
  Confusion Matrix, ROC Curve and Precision-Recall Curve
- [Visualization nodes](../../reference/nodes/categories/visualization.md)
