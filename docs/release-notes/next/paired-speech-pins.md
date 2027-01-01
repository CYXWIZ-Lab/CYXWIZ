kind: added
area: graph-editor
page: user-guide/training/speech-data.md

A table of recordings with their texts leaves by the Data Loader after its Data Input (through a Data Split, or linked straight) by a pin for each of its columns, in place of Data and Labels. They are pins like any other table's: rename them, order them, remove one or add another. Each pin's name is written on the Data Loader's card, and its hover gives what it carries (the audio is the feature node's frames, Float32 [batch, frames, bins], with each row's frames). Only the pins with a wire are read.

Once a pin is wired, the pins stay when a link upstream changes, and Compile names what does not fit its source. Switching the Data Input to another kind of data remakes the pins of each Data Loader it reaches, removes their links, names each removed link under the data strip and in the log, and is one Undo step. A SQL Query whose query drops a table names the link it removes the same way. The Data Input dialog lists the pins with their types in an Output pins card under Speakers, and names the Data Loader they are on. Properties gives the Data Input a Parts row that names that Data Loader or says how to link one; the Data Loader has a row per pin (its type, what it is wired to or not wired, and after Compile the layers that read its lengths).
