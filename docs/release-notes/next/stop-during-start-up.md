kind: fixed
area: training
page: usage/studio_toolbar.md

**Stop** pressed while a run is still starting (its data being read, its model being built) now ends the run before its first epoch, as cancelled. Before, a Stop in that short window could be lost and the run trained every epoch. The same holds for a remote job stopped while it starts.
