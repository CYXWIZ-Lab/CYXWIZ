kind: fixed
area: graph-editor
page: user-guide/graph-editor/canvas.md

**Train no longer marks a saved graph as changed.** Before, opening a saved graph and pressing **Train** put the unsaved mark in the CyxWiz Studio title at once, and it stayed after the run with no edit. Train loads a Data Input's data first, and what that load notes in the node (that the data is loaded, its rows and size, its name in this session, the line under the node with the file's name) was counted as a change. Now the mark counts only changes to the graph itself: settings, nodes, links, names, notes, positions, and a description you typed. The saved file still records the load facts when you save.
