## The vocabulary file

**Vocabulary file** takes one of these:

| File | Used with **Split into** |
| --- | --- |
| A word list, one token on each line | **Spaces**, **Words**, **Characters**, **WordPiece** |
| A BPE vocabulary the Engine saved | **Byte BPE** |
| A published language model's `tokenizer.json`, with its `tokenizer_config.json` in the same folder | **Byte BPE** |

With `tokenizer.json` the node gives the ids the published model was trained
with. See
[Use a published model's tokenizer](../../../user-guide/training/use-a-published-tokenizer.md).
