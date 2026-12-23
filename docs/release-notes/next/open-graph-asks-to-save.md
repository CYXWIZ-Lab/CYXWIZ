kind: fixed
area: graph-editor
page: user-guide/graph-editor/canvas.md

**Opening another graph asks before it replaces unsaved changes.** Before, opening a graph from the Asset Browser, the Studio's **Load...** or **File > Open Model File...** replaced the graph on the canvas at once, and its unsaved changes were lost without a word. Now, when the graph has unsaved changes, CyxWiz Studio asks **Save changes to (graph)?** first: **Save** saves it (an untitled graph asks for a file name) and then opens the other graph, **Don't save** opens it without saving, and **Keep working** (or Escape) leaves everything as it was. If the save fails or you cancel the file name, nothing is replaced and the question says so.
