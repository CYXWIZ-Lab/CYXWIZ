kind: changed
area: training
page: tutorials/audio-classification.md

Audio training writes normalized features directly into the batch tensor.
This removes a temporary host buffer the size of the requested batch.
The training trace still counts one feature upload for the readable clips.
Disabling Normalize also clears the previous transform on a reused batcher.
