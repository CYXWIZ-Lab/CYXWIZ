# Task 51 - BERT Encoder Contracts

This folder groups CyxGraph examples for `done51`.

## Files

- `bert_sequence_classifier_contract.cyxgraph` - explicit BERT-style sequence classifier path: token IDs -> embedding -> positional encoding -> TransformerEncoder -> CLS select -> classifier.
- `bert_token_classifier_contract.cyxgraph` - explicit BERT-style token classifier path: token IDs -> embedding -> positional encoding -> TransformerEncoder -> TimeDistributed token head.

## Training the sequence classifier on a prepared table

For the default eight-step example, select a single CSV with this header and choose `label` as the target.

```csv
tok_0,tok_1,tok_2,tok_3,tok_4,tok_5,tok_6,tok_7,label
1,8,13,3,20,4,5,6,0
2,9,19,0,0,0,0,0,1
```

Use one integer column per step, in order, and one class per row. Keep the starter's `token_column` setting at `token_ids`. When that column is absent and the table has `tok_0`, the sequence classifier recognizes the wide layout. Use IDs in the embedding vocabulary, right-pad with zero and keep Normalize off the token path. Use Data Split on this table for validation and testing. The tabular loader uses Float32 internally, so this route accepts at most 16,777,216 vocabulary entries. Supply enough rows for each split.

The generated PyCyxWiz programs take prepared Int32 batches. For each training batch pass token IDs shaped `[batch, steps]` and labels shaped `[batch]` for the sequence classifier or `[batch, steps]` for the token classifier. The wide CSV layout above is for the Engine sequence classifier only.

## Scope Reminder

Task 51 covers tested BERT-style encoder graph contracts, metadata, export/import, packaged text inference contract, and fail-closed unsupported features. These examples do not claim pretrained BERT checkpoint compatibility, HuggingFace loading, token_type/segment IDs, or GPU transformer kernels.
