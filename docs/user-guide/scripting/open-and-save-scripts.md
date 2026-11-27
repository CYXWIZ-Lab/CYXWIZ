---
title: Open, save and close scripts
description: Open files in Script Editor tabs, save them, close tabs with or without saving, and handle a file that changed on disk.
type: how-to
area: scripting
audience: user
status: stable
since: 1.0.7
owner: scripting
last_reviewed: 2026-11-27
related:
  - script-editor.md
  - notebooks.md
  - edit-code.md
  - ../../usage/preferences.md
---

Use this when you manage the files in the Script Editor: open them, keep
several in tabs, save them and close them without losing work.

## Open a file

- Choose **File > Open Script...** (Ctrl+O), or double-click the file in
  the Asset Browser.
- The editor opens `.py`, `.pyw`, `.cyx` and `.ipynb` files as scripts or
  notebooks. Other text files open for editing, without the run buttons.
- A file that is already open is not opened twice: its tab comes to the
  front.
- The **+** at the end of the tab strip opens an empty tab named
  `Untitled1.cyx` (the number counts up). Opening a file replaces an empty
  untitled tab instead of adding one.
- A file over 4 MB opens read-only in pages of 512 lines; the status bar
  says **Large file, read only** with the lines shown.

To make a new script with a name and a folder, see
[Write and run scripts](script-editor.md#create-or-open-a-script).

## Work with tabs

Each open file has a tab with its name and an icon for its kind (a
notebook, a Python file or another text file). A spinner replaces the icon
while the file loads.

- A dot on the tab means unsaved changes. Hover the tab to see the file's
  full path, or "Not saved yet" for a new file.
- Drag a tab to put it in another place. When the tabs do not fit, arrows
  scroll the strip.
- To close a tab, hover it and select the cross (the dot turns into it),
  middle-click it, or choose **File > Close** (Ctrl+W) in the editor's
  menu. Closing the last tab opens a new empty one.
- Closing a notebook's tab also clears that notebook's variables. Closing
  a tab that is still loading stops the load.

## Close a tab with unsaved changes

When the tab has unsaved changes, or is a new file that was never saved,
**Save Changes?** asks "Save changes to '<name>'?":

- **Yes** saves (asking for a name if the file has none), then closes the
  tab. If you cancel the save, the tab stays open.
- **No** closes the tab and drops the changes.
- **Cancel** keeps the tab open.

## Save

- **Save** (Ctrl+S) and **Save As** (Ctrl+Shift+S) are in the editor's
  **File** menu, and in the main **File** menu when the editor has the
  focus. A file that was never saved asks for a name.
- **File > Save All** (Ctrl+Alt+S) saves every open script with changes and
  the graph on the canvas. **File > Auto Save** saves open scripts every 60
  seconds; scripts that were never saved wait for you to save them.
- The file is written as one step (a crash during the write does not leave
  half a file), as UTF-8, with the line endings it had. **Save As** keeps
  the extension you type.
- A new script with nothing in it but spaces and blank lines cannot be
  saved: **Empty Script Warning** says "Cannot Save Empty Script". Select
  **OK**, write some code, and save again.
- **Preferences > Script Editor** sets the tab size, whitespace, minimap,
  word wrap, line endings of new files, trimming and the final newline. See
  [Preferences](../../usage/preferences.md#script-editor).

## When the file changes on disk

If the file changes on disk while you have unsaved edits, the editor keeps
your edits and shows a band above the code with **Keep my edits** (the next
save writes your edits over the file), **Reload from disk** (drops your
edits) and **Compare** (opens the version on disk in a read-only tab).
Without unsaved edits it reloads.

## Related

- [Write and run scripts](script-editor.md)
- [Notebooks](notebooks.md): saving `.ipynb` and `.cyx` notebooks
- [Find and replace in scripts](find-and-replace.md)
