kind: changed
area: training
page: user-guide/training/measure-and-export-embeddings.md

**Retrieval Metrics no longer holds every distance at once.** It searches the rows in blocks, so its memory grows with the rows and not with their square. Its numbers are the same, except for a row with a NaN: it now always counts as not found, where some devices gave it a place.
