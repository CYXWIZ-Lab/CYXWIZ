---
title: Find and replace in scripts
description: Find and replace text in the open script, and search or replace across the files of a folder with Find in Files and Replace in Files.
type: how-to
area: scripting
audience: user
status: stable
since: 1.0.7
owner: scripting
last_reviewed: 2026-11-27
related:
  - script-editor.md
  - edit-code.md
  - ../../reference/shortcuts.md
  - ../../main-window/menus.md
---

Use this to find a name in the script you are editing, rename it, or look
for and change text in every script of a project.

## Find in the open script

1. Click in the code, then press **Ctrl+F** (or choose **Edit > Find...**,
   or right-click the code and choose **Find...**). The find bar opens at
   the top right of the code; in a narrow editor it is a row across the
   top. If one line of text is selected, the bar starts with it.
2. Type in **Find**. Every match is marked in the code, the current one
   more strongly, and the count reads `3 of 13`, `13 results` or
   **No results**.
3. Press **Enter** or **F3** for the next match, **Shift+Enter** or
   **Shift+F3** for the previous one, or use the arrows at the right of the
   bar.
4. Press **Escape** or select the cross to close the bar.

Set the search with the three toggles beside the field:

| Toggle | Tooltip | What it does |
| --- | --- | --- |
| **Aa** | Match case | Upper and lower case must match |
| **ab** | Whole word | Matches only whole words |
| **.\*** | Regular expression | **Find** is a regular expression (ECMAScript syntax) |

An invalid regular expression turns the text red; hover the field to read
the error.

The find bar works on text tabs only. In notebook mode it does not open.

## Replace in the open script

1. Press **Ctrl+H** (or choose **Edit > Replace...**), or select the
   chevron at the left of the find bar ("Show replace (Ctrl+H)"). A second
   row opens with the **Replace** field.
2. Type the new text.
3. Choose how to replace:
   - **Replace**, or **Enter** in the **Replace** field: replaces the
     selected match and selects the next one. When the selection is not a
     match, it only moves to the next match.
   - **Replace all**: replaces every match in the file in one step, which
     one **Undo** (Ctrl+Z) takes back.

Both buttons are greyed out ("Nothing to replace") when there is no match.
With **.\*** on, the replacement can use `$1`, `$2` for the groups of the
match and `$&` for the whole match. For example, find `(\w+)_old` and
replace with `$1_new` to rename `x_old` to `x_new`.

## Search the files of a folder

1. Choose **Edit > Find in Files...** or press **Ctrl+Shift+F**. This works
   from any panel.
2. In **Find in Files**, fill in:
   - **Search for:** the text to find.
   - **File patterns (e.g., \*.py;\*.cyx):** which files to read. Separate
     patterns with `;`. `*` stands for any characters and `?` for one; case
     does not matter. An empty field reads every file.
   - **Search in:** the folder. It starts empty: type the folder or choose
     **Browse...**. Subfolders are searched too.
3. Optional: tick **Case sensitive**, **Whole word** or **Regex**.
4. Select **Search**. **Results:** lists the matches by file, as
   `line number: line text`, with the file's full path beside its name.
5. Click a result to open its file in the Script Editor.

Limits:

- Each line is listed once, however many matches it has.
- The search stops at 1000 results.
- Long lines are cut to 200 characters in the list.
- The search runs while the dialog waits, so a large folder can make the
  Engine pause until it is done.
- Without text in **Search for:** and a folder in **Search in:**,
  **Search** does nothing.
- With **Regex** on, **Whole word** is not used; add `\b` to the expression
  instead.

**Close** closes the dialog. The search text, patterns and folder stay for
the next time, and **Replace in Files** uses the same ones.

## Replace in the files of a folder

1. Save the scripts you have open, or close them. Replace in Files does
   not change a file that is open in the Script Editor with unsaved edits.
2. Choose **Edit > Replace in Files...** or press **Ctrl+Shift+H**.
3. In **Replace in Files**, fill in **Find:**, **Replace with:**,
   **File patterns (e.g., \*.py;\*.cyx):** and **Search in:** (or
   **Browse...**), and tick the options you want.
4. Optional: select **Find All** to list the matches first.
5. Select **Replace All**. Every match in the files below the folder is
   replaced, and the files are written straight away. The line beside the
   button says what happened, for example `12 replacements in 3 files`,
   and adds how many open files with unsaved edits were skipped and how
   many files could not be written.
6. The results list is searched again and shows what is left.

- There is no undo for **Replace All** in files: the files are changed on
  disk. Use version control, or copy the folder first.
- Files open in the Script Editor without unsaved edits are reloaded with
  the new text.
- Line endings stay as they are.
- With **Regex** on, the replacement is inserted as typed: `$1` is not
  replaced by a group here, unlike the find bar's **Replace**.

## Related

- [Edit code in the Script Editor](edit-code.md)
- [Write and run scripts](script-editor.md)
- [Keyboard shortcuts](../../reference/shortcuts.md)
