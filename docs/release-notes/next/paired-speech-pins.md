kind: added
area: graph-editor
page: user-guide/training/speech-data.md

A paired speech Data Input now has four pins after Dataset: text, speaker, audio and durations, each with its contract on hover. They are there whatever the column settings. Switching the node to another kind of data removes them and their links, names each removed link under the data strip and in the log, and is one Undo step. A SQL Query whose query drops a table names the link it removes the same way in the log. No graph trains from the four pins yet.
