kind: added
area: training
page: user-guide/training/speech-data.md

**Data Input: load recordings with the text spoken in them (paired speech).**

- A table file (CSV, TSV or pipe-separated) has a fifth use, **Paired speech**: each row names a recording and its text, with a speaker, a group and durations when the file has them. The pickers list the file's own columns (*column 1*, *column 2*, ... without a header), find the usual names on their own, and mark a saved column the file no longer has.
- Apply reads every row and opens every recording in the background, with **Stop**, and counts what it leaves out: missing or unreadable audio, empty text, rows that cannot be read, an empty speaker or group cell, durations that are not one whole number per character, a file listed again. **Audit** names each row by its line.
- A file shaped as LJSpeech's `metadata.csv` is named, and **Use these settings** reads it with pipes, no header and quotes as text. Nothing changes until you select it.
- The dialog shows the vocabulary of characters, the speakers with their rows and seconds, the Mel targets, the parts a linked Data Split gives, and the first rows; the Preview tab shows more rows.
- Durations in Align mode come from a Monotonic Alignment node in the graph, which finds them while training; the dialog and Properties say so, and Compile refuses the Data Loader's durations pin wired in that mode.
