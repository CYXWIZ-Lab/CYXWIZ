kind: fixed
area: training
page: user-guide/training/audio.md

A recording named twice in an audio labels CSV became two clips, for example once by its path and once by its bare name. The two could land in Train and in Test. Each file is now one clip, keyed by the file the row resolves to. A later row with the same label is left out and counted, saying which line names it first. A later row with another label refuses the CSV with up to three examples. When such a CSV changes after Apply, training names what changed in the file's first row (it said the file's size or write time had changed).
