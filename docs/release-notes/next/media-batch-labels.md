kind: changed
area: engine
page: main-window/data-input-dialog.md

Image and audio classification avoid an extra label copy when the incoming
IDs are already Int32. Audio batches allocate space for all their labels at once.
