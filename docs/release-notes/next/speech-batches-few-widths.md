kind: changed
area: training
page: user-guide/training/audio.md

Batches of whole recordings come in fewer sizes: with recordings of more than 256 frames, a batch's width is rounded up to a multiple of 32 frames (long texts of paired speech to 16 characters), so a GPU can reuse its memory more often. Each recording keeps its own length, so the added padding changes neither the loss nor the gradients.
