kind: fixed
area: main-window
page: user-guide/training/audio.md

The Data Input's audio options kept the old set's clip lengths, formats and counts after an Apply under the same dataset name loaded another folder, CSV or sample rate. They now show the set that was loaded. The clip-length hover now lists all the layers that read each clip's length under **Whole clip**: Conv1D, Max / Avg Pool 1D and the Batch Norm between them were missing. Compile's Whole clip warning uses the same list.
