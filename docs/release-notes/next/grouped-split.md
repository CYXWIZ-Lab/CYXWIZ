kind: added
area: training
page: user-guide/training/audio.md

**Audio: keep each speaker (or any group column) in one part of the split.**

- A labels CSV on an audio Data Input can name a **Group column** (a speaker, a session). The Data Split then puts every recording of a value in the same part, so the test part holds only voices the model never trained on (on the spoken digits: 89 % with voices mixed, 49 % on a new voice).
- The rule is the same on every machine: each part's count from the ratios, the values in an order drawn from the seed (reordering the CSV moves nothing), each value to the part furthest below its count, and no part with a ratio above 0 left empty while another holds two values. The split is then not by class; the compile says so, warns when a part's share is more than 5 points from its ratio, and refuses fewer values than parts.
- A row with the group cell empty is left out and counted. Checkpoints record the group column, and Run Test refuses a Data Input that keeps another one. Sets, graphs and checkpoints without a group column keep their fingerprints, prepared sets and splits.
- `examples/datasets/spoken_digits/utterances.csv` lists the 400 spoken-digit clips with their speaker.
- A labels CSV that gives one file two rows with the same label but different groups is refused, as two labels are; the message now names the cell that differs ("row(s) give a file another value than its first row ... (speaker on line 2: george, on line 50: theo)").
