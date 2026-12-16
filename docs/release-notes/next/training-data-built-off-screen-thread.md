kind: changed
area: training
page: main-window/training-dashboard.md

Train no longer reads a dataset that was registered without a Data Input (the older dataset list from before tables were loaded through a Data Input). Such a dataset is refused by name, with the fix: load its file through a Data Input and Apply it. When Train refuses a run before it starts, the Training Dashboard now shows the reason (for example, a dataset that is not loaded) instead of a general "could not start" message. The batches of a large table on disk, an audio set or a run with Validation and Test inputs are now prepared on the training thread, so the Engine stays responsive while they load; if they cannot be prepared, the run ends as failed with the reason in the Training Dashboard and the Tasks panel. Layer snapshots taken on chosen items now work when batches are prefetched; before, they switched off with prefetch on.
