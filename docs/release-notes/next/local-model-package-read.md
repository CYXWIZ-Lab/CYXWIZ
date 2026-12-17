kind: changed
area: deployment
page: user-guide/deployment/export-a-model.md

The local inference server now reads a model package once for weights, metadata, tokenizer and sequence vocabularies. This saves repeated reads of all weights and keeps the loaded assets together when a newer export replaces the file.
