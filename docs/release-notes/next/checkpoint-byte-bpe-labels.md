kind: fixed
area: training
page: user-guide/training/checkpoints-and-early-stopping.md

A language model with a Byte BPE vocabulary could not save a checkpoint: writing the checkpoint's tokenizer failed with "invalid UTF-8 byte at index 0: 0x80" (a Byte BPE token can be one byte of a UTF-8 sequence, which a JSON string cannot carry), and the run stopped after its first epoch with that error. The checkpoint now keeps every token exactly (`tokenizer/sequence.json` gains `labels_hex`); checkpoints written by earlier Engines still read.
