kind: fixed
area: training
page: internals/architecture/compute-back-ends.md

Large models train faster on a GPU. A model of about 200 parameter tensors or more with the Adam optimizer could pass a fixed count of memory buffers, and from then on no buffer was ever reused. The count is now high enough, and the memory kept for reuse is bounded by the device's own memory instead: it no longer grows past what a graphics card has. A text to speech model of 68 layers went from about 1.7 to 0.9 seconds a step on a 4 GB card.
