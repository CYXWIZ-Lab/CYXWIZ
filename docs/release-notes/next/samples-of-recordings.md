kind: added
area: engine
page: user-guide/data-studio/explore-recordings.md

**Data Studio: look at and listen to a set of recordings.**

- **Explore > Images** is now **Explore > Samples**, for images and for recordings. It has the same Grid, List and Viewer, with new filters by any column that groups the set (class, speaker, ...) and by the part of the split, and a search.
- Recordings show their wave with Play and Stop, and one at a time their wave at its true level, their Mel picture as the graph makes it, and what the model hears of them next to the original.
- Checks find the recordings that are quiet, mostly silent, clipped, exact copies, empty or cannot be read.
- **Explore > Profile** shows the lengths, levels and silence of a set of recordings, the same by class or speaker, what was found, the mean and spread of each Mel band on the training recordings, and the prepared sets on disk.
- The facts are an index table (`<dataset>_index`), built in the background and kept in the project, so opening the set again reads only the files that changed.
