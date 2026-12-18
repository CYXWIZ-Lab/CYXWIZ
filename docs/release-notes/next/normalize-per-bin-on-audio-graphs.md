kind: changed
area: training
page: user-guide/training/audio.md

**A new Normalize on an audio graph starts at Per bin.** **From the training rows**, the choice for new Normalize nodes, is refused on audio at Compile (it would count each clip's padding), so a Normalize added to an audio graph used to be refused until its **Statistics** was changed. It now starts at **Per bin, fitted on Train** there. A Normalize added after a node follows the data that feeds it (audio or a feature node upstream: Per bin; a table or images: From the training rows); one added from the Nodes panel or a menu follows the Data Input the run trains on. Tables and images keep From the training rows. Saved graphs, and pasted or duplicated nodes, keep their values.
