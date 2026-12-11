kind: changed
area: training
page: concepts/padded-token-rows.md

The Embedding that reads a Text Tokenizer's ids is checked against the vocabulary. The Tokenizer now writes its vocabulary size and pad id with its table; an Embedding with fewer rows (`num_embeddings`) than the vocabulary stops the run before the first step, naming the node and both numbers (it stopped at the first batch that held a high id, possibly late in an epoch). Compiling the graph says the same when the tokenized table is loaded, and warns when `num_embeddings` is below the Tokenizer's Max vocabulary size, or when `padding_idx` is set and is not the Tokenizer's pad value (advising the pad value as `padding_idx` only when the Embedding has that row; otherwise raising `num_embeddings` first). Token tagging and language models still set the Embedding's rows from the vocabulary built from the data, and the run log now says so, naming the node and the typed and set values.
