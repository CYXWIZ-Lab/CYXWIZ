---
title: Edit code in the Script Editor
description: Use the right-click menu, line and case commands, comments, Go to Line, breadcrumbs, completion and several cursors in the Script Editor.
type: how-to
area: scripting
audience: user
status: stable
since: 1.0.7
owner: scripting
last_reviewed: 2026-11-27
related:
  - script-editor.md
  - find-and-replace.md
  - debug-a-script.md
  - ../../reference/shortcuts.md
  - ../../main-window/menus.md
---

Use this to change code faster than by typing: move and copy lines,
comment blocks out, change case, jump to a line or a function, and let the
editor complete names.

## Before you start

- A script is open as text. These commands do nothing in notebook mode
  or in the read-only view of a large file.
- Click in the code first. Until the Script Editor has the focus, the
  script commands in the main **Edit** menu are greyed out with "Click in
  the Script Editor first. This command edits script text."

## Use the right-click menu

Right-click in the code. The menu acts at the place you clicked:

| Item | Key | What it does |
| --- | --- | --- |
| **Go to definition** | F12 | Opens where the name is defined |
| **Show completions** | Ctrl+Space | Opens the completion list |
| **Show signature** | Ctrl+Shift+Space | Shows the parameters of the call |
| **Run selection** | F9 | Runs the selected lines; greyed out without a selection |
| **Run section** | Ctrl+Enter | Runs the `%%` section around the cursor |
| **Cut**, **Copy**, **Paste** | Ctrl+X, Ctrl+C, Ctrl+V | **Paste** is greyed out when the clipboard holds no text |
| **Toggle line comment** | Ctrl+/ | See [Comment code out](#comment-code-out) |
| **Fold** or **Unfold** | Ctrl+Shift+[ or Ctrl+Shift+] | Shown only on a line that starts a block |
| **Fold all**, **Unfold all** | | Every block in the file |
| **Select every occurrence** | Ctrl+Shift+L | A cursor on each copy of the word |
| **Go to line...** | Ctrl+G | Opens **Go to Line** |
| **Find...** | Ctrl+F | Opens the find bar; see [Find and replace in scripts](find-and-replace.md) |

**Run selection** and **Run section** are greyed out while another script,
cell or Console command runs.

With no text selected, **Cut** and **Copy** take the whole line the cursor
is on.

## Work on whole lines

Choose **Edit > Lines** in the main menu bar:

| Item | Key | What it does |
| --- | --- | --- |
| **Duplicate Line** | Ctrl+D | Copies the line, or the selected lines, below itself; the cursor moves to the copy |
| **Move Line Up** / **Move Line Down** | Alt+Up / Alt+Down | Moves the line, or the selected lines, one line; nothing happens at the top or the end of the file |
| **Indent** / **Outdent** | Tab / Shift+Tab | Adds or removes one indent level on the selected lines |
| **Join Lines** | Ctrl+J | Joins the selected lines into one, with one space between them; with no lines selected, joins the line with the next one |
| **Sort Ascending (A-Z)** / **Sort Descending (Z-A)** | | Sorts the selected lines |

- These commands work on every cursor when you have several.
- **Join Lines** removes the indentation of the lines it joins and the
  spaces at their ends.
- Sorting needs at least two lines selected. A selection that ends at the
  start of a line does not include that line. Lines sort by character
  code, so `B` comes before `a`.
- Each command is one step for **Undo** (Ctrl+Z).

## Change the case of text

1. Select the text.
2. Choose **Edit > Transform Text**, then **UPPERCASE**, **lowercase** or
   **Title Case**.

**Title Case** makes the first letter after each space upper case and the
other letters lower case. Only the letters A to Z change; accented and
other letters stay as they are. Without a selection nothing changes.

## Comment code out

- **Edit > Toggle Line Comment** (Ctrl+/) puts `# ` in front of the
  selected lines, at the smallest indentation among them, so the block
  keeps its shape. When every selected line already starts with `#`, it
  removes the `#` and the space after it. Blank lines are left alone.
- **Edit > Toggle Block Comment** (Shift+Alt+A) puts `"""` before and after
  the selected text. When the selection starts and ends with `"""`, it
  removes them. It needs a selection.

A `"""` block is a string, not a comment: Python still reads it, so it
works best around whole statements.

## Go to a line

1. Choose **Edit > Go to Line...**, press **Ctrl+G**, or right-click the
   code and choose **Go to line...**.
2. In **Go to Line**, type the number in **Enter line number:**.
3. Select **Go** or press **Enter**. **Cancel** closes the dialog.

The cursor moves to the start of that line, and a folded block around it
opens. A number below 1 becomes 1; a number past the end goes to the last
line. On the Studio canvas, Ctrl+G groups nodes instead.

## Use the breadcrumbs

The line above the code shows where the cursor is: the folder, the file
and the `class` and `def` blocks around the cursor, for example
`scripts › train.py › Trainer › fit()`.

- Hover the folder to see its full path. A file that was never saved shows
  **Not saved**.
- Click a class or function to go to its first line.
- In a narrow editor (under about 620 pixels wide) the folder and file
  become `…` and only the innermost block is shown.

## Complete names and see signatures

- **Completion**: **Ctrl+Space**, or start typing; **Enter** or **Tab**
  inserts. With the list open, **Ctrl+Space** shows or hides the details.
- **Signature**: **Ctrl+Shift+Space**, and on its own when you type `(` or
  `,` in a call.
- **Go to definition**: **F12** or **Ctrl+click** a name.
- **Problems**: pyflakes checks the file as you type. The count in the
  status bar opens the **Problems** list; click a row to go to its line.

These come from Jedi and pyflakes, which ship with the Engine, and need
Python to be running.

## Use several cursors

**Alt+click** adds a cursor where you click, **Ctrl+Alt+Up** / **Down** one
on the line above or below, and **Ctrl+Shift+L** one on every occurrence of
the word. **Escape** goes back to one cursor. The status bar shows how many
cursors you have.

## Related

- [Write and run scripts](script-editor.md)
- [Find and replace in scripts](find-and-replace.md)
- [Keyboard shortcuts](../../reference/shortcuts.md#script-editor)
- [Menus](../../main-window/menus.md)
