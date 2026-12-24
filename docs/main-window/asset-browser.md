---
title: Asset Browser
description: The panel that shows the open project's folders and files, previews them, opens them and creates new files.
type: reference
area: general
audience: user
status: stable
since: 1.0.7
owner: main-window
last_reviewed: 2026-12-23
related:
  - table-viewer.md
  - data-input-dialog.md
  - ../user-guide/scripting/script-editor.md
redirect_from:
  - ../usage/asset_browser.md
---

The **Asset Browser** (left dock) shows the open project's folders and
files as a tree. The **Search...** field above the tree filters it by name,
ignoring case, and opens every folder that holds a match. Click a file to
preview it in the pane under the tree. Clear the search to restore the folders
you had open. During a search, **Ctrl+A** selects names that match. A folder
shown only because a file inside it matches stays out of the selection.
**Shift-click** also skips those folders between the two items you click.

While the tree is visible, the browser checks for changes about every two
seconds. During project Python setup it waits for setup to finish before
checking inside the project's `python` folder. It continues to check the
rest of the project. Changes inside the root `cache` folder and writes to
`.tmp` files do not trigger a refresh on their own. Use **Refresh** or
**F5** to read the tree immediately. Directory links appear as folders
without expanding the linked tree.

## Toolbar

The buttons above the search field, from the left (hover one for its name):

| Button | What it does |
| --- | --- |
| Refresh | Reads the project folder again (F5) |
| **New Folder** | Opens **New Folder** (see [Dialogs](#dialogs)) |
| **Expand All** / **Collapse All** | Opens or closes every folder in the tree |
| **Show hidden files** / **Hide hidden files** (eye) | Shows or hides files and folders whose name starts with a dot, and reads the tree again |
| **Show the file preview** / **Hide the file preview** (columns) | Shows or hides the preview pane under the tree |
| **Sort by** (`Name`, `Date`, `Size`, `Type`) | Sorts by name, newest first, largest first, or by file type. Folders come first. Ties use the name. Closed folders take the new order when you open them. |

## Double-click

| File | What happens |
| --- | --- |
| A table file (CSV, TSV, Parquet, JSON Lines, Feather, Arrow IPC, ARFF, NumPy, and HDF5 or Excel when the build has them) | Opens in the **Table Viewer**: the loaded dataset when a Data Input loaded the file, otherwise the file's first 200,000 rows, read in a task. Nothing is loaded into the graph. A file over 1 GB is refused with a note: create a Data Input, which reads it from disk. |
| A recording (WAV, FLAC, OGG, Opus, AIFF, MP3) | Plays it in the [preview pane](#recordings), which opens when it is hidden. |
| Another data file (images, ...) | Creates a Data Input node for it. |
| A graph (`.cyxgraph`) | Opens it in CyxWiz Studio. When the graph there has unsaved changes, Studio asks **Save changes to (graph)?** first. |
| A text file | Opens it in the Script Editor. |

The Script Editor opens `.py`, `.pyw`, `.cyx`, `.ipynb`, `.csv`, `.tsv`,
`.json`, `.yaml`, `.yml`, `.toml`, `.ini`, `.cfg`, `.conf`, `.txt`, `.md`,
`.log` and `.rst` files.

## The preview pane

Text and table previews load in the background. You can keep browsing while
**Reading preview...** is visible. Selecting a different file replaces the
pending preview. When you select several files, the pane follows the file
you clicked if it remains selected.

The CSV and TSV previews keep quoted line breaks inside their cells. If a
row crosses the preview limit, the pane shows only the complete rows that
fit. The preview also recognizes `.tab`, `.pq`, `.fea` and `.ipc` files.

The preview pane and **Quick Preview** can show different images at the same
time. Each keeps its own image on the GPU and releases it when you switch
that preview to a different image.

When the Asset Browser detects a change in a file's size or modification
time, it refreshes the open preview. **Date** sorting and change detection
use the full timestamp, even when two files show the same minute. Press
**F5** in the Asset Browser if an edit preserved both size and timestamp.

For a dataset already loaded by **Data Input**, the pane shows the loaded
rows. Reload the dataset to pick up edits on disk. For tables with more than
511 columns, use **Next columns** and **Previous columns** to step through
128 columns at a time.

In a narrow pane, the loaded dataset name wraps to fit. If the status line
is cut off, hover over it to see the project name and any action message.

### Recordings

A recording's preview has:

- **Play** / **Stop** and where the sound is. One sound plays at a time;
  selecting another file, or closing the panel, stops it;
- its length, format and level (the peak and the RMS, in dB below full scale);
- its waveform, scaled to its peak, with a line where the sound is;
- a Mel spectrogram. **As the graph's Mel node** computes it with the settings
  of the open graph's Mel Spectrogram and the sample rate of its Data Input,
  so you see what the model gets, before any Normalize. **Finer** uses shorter
  steps for more detail and changes nothing in the graph. With no Mel
  Spectrogram after a Data Input, only the finer one is shown.

Several channels are averaged, as a Data Input does. Of a recording longer
than 60 seconds, the first 60 are shown and played, and the pane says so.
**Quick Preview** shows the same in its own window. M4A, AAC and WMA files are
not read; the pane names the types that are.

### Buttons

Under a file's preview, buttons take it further:

- a dataset a Data Input has loaded: **Open in Data Studio** and **Create
  Data Input**;
- another data file: **Create Data Input**;
- a table file: **Open in Table Viewer**;
- a recording: **Show in folder**;
- a graph: **Open in CyxWiz Studio**;
- a Python file: **Open in Script Editor**; another text file: **Open as
  text**.

## Creating files

Right-click a folder or file and choose **New**, or right-click the empty
space below the tree (the **Project** menu, which works on the project
folder):

| Item | What it creates |
| --- | --- |
| **Script...** | A Python (`.py`) or CyxWiz (`.cyx`) script. Same dialog as **File > New Script** and Ctrl+N. |
| **File...** | A text file: **Text** (`.txt`), **Markdown** (`.md`), **JSON** (`.json`), **YAML** (`.yaml`) or **CSV** (`.csv`). |
| **Folder...** | A folder. |

The **New file** dialog:

- **Name**: the extension of the chosen type is added unless the name
  already has one. For another kind, type its extension in the name:
  `config.toml`, `settings.ini`. `.env` is a name, not an extension, so it
  becomes `.env.txt`.
- **Folder**: the folder you right-clicked (a file's own folder when you
  right-clicked a file), or the project folder from the Project menu.
  **Browse...** picks another.
- **Creates** shows the full path. Characters Windows rejects
  (`< > : " / \ | ? *`) and reserved names (`nul`, `con`, ...) are refused.
  An existing file of that name is replaced, with a warning first.
- **Create and open** writes the file and opens it in the Script Editor. A
  Markdown file starts with a `# title` line from its name, a JSON file with
  `{ }`; the others start empty. A file the Script Editor does not open is
  created but not opened.

## The right-click menu

| On | Items |
| --- | --- |
| Any folder or file | **New**, **Copy**, **Cut**, **Paste**, **Rename**, **Delete**, **Show in Explorer**, **Open in Terminal** |
| A table file | **Open in Table Viewer** |
| A file the Script Editor opens | **Open**, or **Open as text** for a data file |
| A data file | **Create Data Input** (a configured Data Input node) |
| Another file that has a preview | **Quick Preview** |
| A graph | **Open in CyxWiz Studio** |
| The empty space below the tree | The **Project** menu, with **Refresh** |

Drag a file or folder onto a folder to move it there. When the name is
already taken there, the moved item gets `_1`, `_2`, ... added to its name.

## Dialogs

| Dialog | Opens from | What it holds |
| --- | --- | --- |
| **Rename Asset** | **Rename**, or F2 | *Rename: &lt;name&gt;*, a field with the current name, **Rename** and **Cancel** |
| **Delete Asset** | **Delete**, or Del | The name (or, for several items, how many and the first five names), *This action cannot be undone*, **Delete** and **Cancel**. **Delete** removes the files and folders from the disk, folders with everything in them. |
| **New Folder** | **New > Folder...**, or the toolbar button | *Create a new folder*, a name field, **Create** and **Cancel**. The folder goes in the folder you right-clicked (a file's own folder for a file), otherwise in the project folder. |
| **No Project Open** | **New Folder** with no project open | *Cannot create a new folder without an open project.* and **OK**. Create or open a project first. |

## JSON previews

Where a JSON file shows as a tree (for example in **Quick Preview**),
right-click a key or value:

- **Copy Value** copies it: a text value as plain text, anything else as
  indented JSON;
- **Copy as JSON** copies it as indented JSON, a text value with its quotes.

## Shortcuts

While the Asset Browser has focus:

| Key | Action |
| --- | --- |
| F2 | Rename the selected item |
| Del | Delete the selection (asks first) |
| Ctrl+C / Ctrl+X / Ctrl+V | Copy, cut, paste |
| Ctrl+N | New script |
| Ctrl+A | Select all visible items, or all matching names during a search |
| F5 | Refresh |
| Esc | Clear the selection |

They do not fire while you type in a text field (the search box, a dialog's
fields) or while one of its dialogs is open: there Ctrl+A and Del edit the
text.

## Related

- [Table Viewer](table-viewer.md)
- [The Data Input dialog](data-input-dialog.md)
- [Write and run scripts](../user-guide/scripting/script-editor.md)
