A shortcut belongs to the window that has keyboard focus. The same key can
do a different, matching action in another window: **F5** runs the script in
the Script Editor and starts training everywhere else. A key the focused
window handles itself wins over the global key.

The Engine lists the same table in **Help > Keyboard Shortcuts...**, which
opens **File > Preferences... > Shortcuts**. There you can filter by window and
search with **Search actions or keys**. You can't change the keys today.

The keyboard tables on this page are generated from that table; the mouse
gestures, the keys of the Nodes panel and the Start page, and the notes are
written by hand. It is one page on purpose, so that a search for a key finds
every place it works. Every menu command, with its key, is in the
[Menu reference](menus.md).

## How shortcuts are handled

- While a modal dialog or the code-completion list is open, global shortcuts
  are off. In the Engine's dialogs, **Esc** chooses **Cancel**, and in a
  one-button message both **Enter** and **Esc** choose **OK**.
- While you type in a text field on the canvas, the canvas keys (**M**,
  **F**, **Ctrl+A** and the others) type into the field instead.
- A global shortcut runs even when its menu item is greyed out. If nothing
  happens, open the menu and hover the item: the status bar says why it is
  not available.
- On macOS, every **Ctrl** shortcut is a **Cmd** shortcut (**Cmd+S** saves,
  **Cmd+P** opens the Command Palette), though menus and this page say
  **Ctrl**. **Ctrl**+click is **Cmd**+click, and **Control**+click is a
  right-click. **Cmd+H**, **Cmd+M** and **Cmd+Q** belong to the macOS app menu
  (hide, minimise, quit), so the Script Editor's **Ctrl+H** (Replace) is
  reached from its menu there.

## Everywhere

<!-- shortcuts: Everywhere -->

In the **Command Palette**, type to filter, use **Up** and **Down** to move,
**Enter** to run the selected command and **Esc** to close.

## Studio canvas

These keys work while the **CyxWiz Studio** canvas has focus. Click an empty
part of the canvas first.

<!-- shortcuts: Studio canvas -->

- **+** and **-** (also on the keypad) zoom in or out around the centre of
  the view.
- **Ctrl+Z** undoes up to 50 steps.
- **Ctrl+X**, **Ctrl+C** and **Ctrl+V** take the links between the selected
  nodes with them.
- **Delete** also deletes the selected note.
- **Esc** closes the find bar; with the find bar closed it closes an open
  menu, else it clears the selection.
- **Enter** and **Shift+Enter** in the find bar go to the next and previous
  match, as **F3** and **Shift+F3** do.
- **Ctrl+Shift+U** needs two or more selected nodes.

Mouse on the canvas:

| Mouse | Action |
| --- | --- |
| Wheel | Zoom toward the pointer, from 25 % to 200 % |
| Left-drag on empty canvas | Pan the view. There is no box selection. |
| Click a node | Select it |
| **Ctrl**+click a node | Add it to the selection, or remove it |
| Double-click a node | Open its dialog, or expand a subgraph |
| Double-click a group band, frame title or note | Rename the group, edit the frame, or edit the note |
| **Ctrl**+drag the input end of a link | Detach the link; drop it on empty canvas to remove it |
| Right-click | The canvas, node, frame or note menu |

In the canvas **Search nodes...** box: **Up** and **Down** move through the
results, **Enter** adds the selected node and **Esc** closes the list. No key
moves the focus into this box; click it. See
[Find and add nodes](../user-guide/graph-editor/find-and-add-nodes.md).

## Nodes panel

| Keys | Action |
| --- | --- |
| **/** | Move to the panel's search field |
| **Esc** | Clear the search |

## Start page

| Keys | Action |
| --- | --- |
| **Ctrl+N** | Create a new project |
| **Ctrl+O** | Open a project |
| **Enter** | Open the selected recent project |

In the main window the project keys are **Ctrl+Shift+N** and
**Ctrl+Shift+O** (see [Same key, different action](#same-key-different-action)).

## Script Editor

<!-- shortcuts: Script Editor -->

### While debugging a script

<!-- shortcuts: Script Editor, debugging -->

**F11** while debugging also switches the Engine to full screen, because the
global **F11** still runs. Press **F11** again outside the debugger, or use
**View > Full Screen**, to leave full screen.

### Notebook mode

The letter keys work in command mode, when no cell is being edited.

<!-- shortcuts: Script Editor, notebook -->

## Variable Explorer

<!-- shortcuts: Variable Explorer -->

## Table Viewer

<!-- shortcuts: Table Viewer -->

**Ctrl+S** in the Table Viewer also runs **File > Save**, so the project's
open scripts and graph are saved at the same time.

## Data Studio

<!-- shortcuts: Data Studio -->

## Same key, different action

<!-- shortcuts: same key -->

On the Start page, **Ctrl+N** and **Ctrl+O** create and open a project.
Clicking **File > Save As...** always copies the whole project, whichever
window has focus.

## Changes

- Changed in 1.0.8: on the canvas, **Ctrl+S** and **Ctrl+Shift+S** save the
  graph, and **+** and **-** zoom around the centre of the view.
