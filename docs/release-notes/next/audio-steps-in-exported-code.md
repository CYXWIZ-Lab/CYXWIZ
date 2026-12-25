kind: changed
area: training
page: user-guide/training/audio.md

**Code** exported from an audio graph now lists, in comments at the top, what the Engine does to the recordings before the model reads them: **Voice Activity**, **Audio Augmentation**, the feature node and **Normalize**, each with the settings that are not its defaults. The code itself still holds the model alone. The new **Kaldi Filterbank** and **Chroma** nodes and the extra values per frame give the exported recurrent layers their right `input_size`.
