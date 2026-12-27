kind: added
area: training
page: user-guide/training/use-a-published-tokenizer.md

**Published tokenizers.** A **Text Tokenizer**'s **Vocabulary file** can be the `tokenizer.json` of a downloaded language model. The Engine follows the file's own split patterns, normalizer, special tokens and ids, and gives the same token ids as the model's own library: GPT-2, SmolLM2, Qwen2.5 and Llama 3 style files. It refuses a file it cannot follow, with the reason. Exported models carry the tokenizer, and Python has `Vocabulary.from_published`.
