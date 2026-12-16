kind: changed
area: engine
page: user-guide/training/audio.md

Graph compilation skips the recording list when checking fixed audio lengths.
Whole clip checks find both length limits in one pass. The placement plan describes
how the Engine reuses prepared audio in GPU memory or from a mapped file.
