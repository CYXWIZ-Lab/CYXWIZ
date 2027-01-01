---
title: Move around the canvas
description: Pan, zoom, select, delete and undo on the CyxWiz Studio canvas, and start a graph from an empty one.
type: how-to
area: graph-editor
audience: user
status: stable
since: 1.0.7
owner: graph-editor
last_reviewed: 2026-12-31
related:
  - find-and-add-nodes.md
  - connect-nodes.md
  - groups-frames-and-names.md
  - ../../reference/shortcuts.md
---

The canvas is the **CyxWiz Studio** window: the grid where you place nodes
and link them into a graph. Its tab names the open graph ("Untitled" when
there is none) and shows a dot while it has unsaved changes.

Most canvas keys work only while the canvas has focus. Click an empty part
of the canvas first if a key seems to do nothing.

## Start from an empty canvas

An empty canvas shows **Start a graph** with three buttons:

- **Search nodes**: puts the cursor in the **Search nodes...** box at the
  top right of the canvas. Type a name and press Enter.
- **Open the Nodes panel**: shows the **Nodes** panel. Drag a node from it
  onto the canvas.
- **Open an example graph**: lists five starter graphs: **Binary image
  classification**, **Multiclass image classification**, **Text
  classification**, **Audio classification** and **Time-series
  forecasting**. Each trains at once on a small sample in
  `examples/datasets`, offline. The graph opens untitled, so **Save** asks
  for a name.

The example button appears only when the Engine finds the `examples/cyxgraph`
folder. Source checkouts and packages built from the current code include
it; the 1.0.7 release packages do not. If you
started the Engine from somewhere else, the hint still mentions example
graphs but the button is missing; open an example with **File** or the
start page instead.

See [Find and add nodes](find-and-add-nodes.md) for every other way to add
a node.

## Pan and zoom

| To | Do this |
| --- | --- |
| Pan | Left-drag on an empty part of the canvas. |
| Zoom toward the pointer | Turn the mouse wheel. |
| Zoom around the centre | Press **+** or **-** (the keypad keys work too). |
| Zoom to a set level | Studio bar **View** menu: the **-** and **+** buttons beside **Zoom**, or **Zoom to 100%**. |
| See every node | Press **F** with nothing selected, or **View > Fit all nodes** on the Studio bar. |
| See the selected nodes | Press **F** with nodes selected. |
| Overview | Press **M** for the minimap, or **View > Minimaps > Studio Minimap**. Click the minimap to move the view; right-click it to move it to a corner or hide it. |

Zoom runs from 25% to 200%. A node, its pins and its links scale together.
The Studio bar's **View** button shows the
current level.

Left-drag on empty canvas always pans. There is no box (rubber-band)
selection: use Ctrl+click or **Ctrl+A** instead.

## Inspect a node or pin

1. Hover over a node to read its purpose and available settings. Open
   **Info** for the full reference. Hovering leaves your selection in place.
   If the tooltip shows a page count, use **Page Up** and **Page Down**
   to read longer notes or error messages.
2. Move the pointer onto a pin to check its direction, data type and
   connections. **From** identifies the source of an input. **To** shows
   where an output goes. A count beside the name indicates additional links.
3. Turn the mouse wheel to zoom. The tooltip keeps the interface text size
   and follows the node or pin under the pointer.

On **Multi-Head Attention**, connect the sequence to **Query**. The layer
uses it for all three projections. Leave **Key**, **Value** and **Mask**
disconnected. Use **Cross Attention** for a separate sequence.

When a compiled shape is available, compare it with the shape from a
matching Local Debug or Studio Debugger capture. A capture can contain fewer
examples than the training batch. Studio omits the recorded shape when it
cannot identify the source unambiguously or while training is active.
See [The canvas while a graph trains](canvas-while-training.md) for live
progress and run metrics.

## Select nodes

- Click a node to select it. The **Properties** panel shows its settings.
- **Ctrl+click** a node to add it to the selection or take it out.
- **Ctrl+A** selects every node.
- **Esc** closes the find bar or an open menu first; pressed again, it
  clears the selection.

Hover a node for its description, its settings and, during or after a run,
its run state (Executing..., Completed, Error or Pending...).

## Find a node

1. Press **Ctrl+F**, or choose **View > Find in the graph** on the Studio
   bar. A bar opens in the canvas's top-left corner.
2. Type part of a node's name, its type, or a setting's name or value
   (`dense`, `relu`, `0.001`). Every match gets a ring; the view centres on
   the current one.
3. Press **Enter** or **F3** for the next match, **Shift+Enter** or
   **Shift+F3** for the previous one, **Esc** to close the bar.

## Move, delete and duplicate

- Hold the left or the right button on a node and drag to move it. A
  double-click opens its settings when you let go without moving.
- Press **Delete** to remove the selected nodes and their links, or
  right-click a node and choose **Delete**. **Delete** does not remove a
  link; see [Connect nodes](connect-nodes.md#remove-a-link).
- **Ctrl+D** duplicates the selection. To duplicate just one node, right-click
  it and choose **Duplicate**. **Ctrl+C**, **Ctrl+X** and **Ctrl+V** copy, cut
  and paste the selection. The editor looks for free space near the centre
  of the view for a single node. Multiple nodes keep their relative positions.
  Press **F** to bring the selection into view.
- Deleting or cutting a selection takes one undo step. A Data Input that
  shares a loaded dataset with another input keeps access when you delete
  the other input.
- Right-click empty canvas and choose **Actions > Align / Distribute** to
  line up two or more selected nodes, or **Auto Layout (Grid)** to tidy
  them.
- To empty the canvas, click the graph name on the Studio bar and choose
  **Clear the canvas...**. The question names how many nodes and links go;
  **Ctrl+Z** brings them back.

## The node menu

Right-click a node to open its menu when you let go; held and moved, the
right button drags the node. The menu's first line, greyed, is the node's
name: it tells you which node the menu acts on, and is not a command.

| Item | What it does |
| --- | --- |
| **Set Description...** | A note shown with the node; see [Organise a graph](groups-frames-and-names.md) |
| **Rename...** | Renames the node on the canvas |
| **Duplicate** (Ctrl+D) | Copies this node only |
| **Delete** | Removes the node and its links |
| **Configure...** | Selects the node and opens its dialog (a Plot or Dashboard node: its window), or shows it in **Properties** |
| **Add input** | Only for a node that takes more inputs, such as an SQL step: one more input with its own pin. Greyed at the node's limit; hover it for the reason. See [Add another input](../data-studio/sql-workbench.md#add-another-input) |
| **Add a guided step after** | SQL Query nodes only; see [Guided steps](../data-studio/guided-steps.md) |
| **Explain in Studio Debugger** | Opens the Studio Debugger on this node; see [Studio Debugger](../training/studio-debugger.md) |
| **Remove from Group** | Only for a node in a group: takes it out of the group |

Right-click empty canvas for the canvas menu (add nodes, **Actions**).

## Undo and redo

- **Ctrl+Z** undoes, **Ctrl+Y** or **Ctrl+Shift+Z** redoes. The canvas keeps
  the last 50 steps.
- Undo covers adding, moving and deleting nodes, links, subgraphs and notes.
- Changing a setting in **Properties** or a node dialog is not an undo step
  of its own. **Ctrl+Z** goes back to the graph as it was before the last
  canvas change, so it also takes back every setting you changed since
  then. Check your settings after an undo.
- Adding, renaming or removing an input of an SQL step in **Properties** is
  an undo step, because it changes the node's pins and links.
- You can also undo group edits and frame moves or resizes. See
  [Organise a graph](groups-frames-and-names.md).

## Save the graph

With the canvas focused, **Ctrl+S** saves the graph as a `.cyxgraph` file
and **Ctrl+Shift+S** saves it under a new name. On an empty canvas the
Engine says **Nothing to save yet**. **File > Save** in the menu bar saves
the graph together with your scripts, layout and project settings.

The dot in the tab counts only changes to the graph itself: its settings,
nodes, links, names, notes, positions, and a description you typed. A run
does not add it. When **Train** loads a Data Input's data first, what the
load notes in the node (that the data is loaded, its rows and size, the line
under the node with the file's name) is not a change; the file still records
it the next time you save.

Opening another graph replaces the one on the canvas, and **Ctrl+Z** does
not bring it back. So when the graph has unsaved changes, opening another
one (double-click or **Open in CyxWiz Studio** in the Asset Browser,
**Load...** in the Studio's graph menu, **File > Open Model File...**)
asks **Save changes to (graph)?** first:

| Answer | What happens |
| --- | --- |
| **Save** | Saves the graph, then opens the other one. An untitled graph shows **Save...**, which asks for a file name. If the save fails or you cancel the file name, nothing is replaced and the question says so. |
| **Don't save** | Opens the other graph; the changes are lost. |
| **Keep working** (or Escape) | Nothing happens; the graph stays as it was. |

While a run keeps the graph busy, nothing asks: the graph cannot be
replaced then, and Studio says why.

## Organise a large graph

Groups, frames, notes and node names keep a big graph readable. See
[Organise a graph with groups, frames, notes and names](groups-frames-and-names.md).

## While a graph trains

Lights run along the training path, the gradients come back in amber, and
the links carry the run's batch shapes and loss. See
[The canvas while a graph trains](canvas-while-training.md).

## Changes

- Changed in 1.0.8: the empty canvas shows **Start a graph** with its three
  buttons.
- Changed in 1.0.8: while a graph trains, lights run along its training
  path instead of every link pulsing.
- Changed in 1.0.8: a run no longer puts the unsaved dot on a saved graph.
- Changed in 1.0.8: opening another graph over unsaved changes asks
  **Save changes to (graph)?** first.

## Related

- [Find and add nodes](find-and-add-nodes.md)
- [Connect nodes](connect-nodes.md)
- [The canvas while a graph trains](canvas-while-training.md)
- [Keyboard shortcuts](../../reference/shortcuts.md)
