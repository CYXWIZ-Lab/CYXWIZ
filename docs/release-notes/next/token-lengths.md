kind: changed
area: training
page: concepts/padded-token-rows.md

Training now counts each padded row's real tokens (its length), from the Tokenizer's **Pad value** for a token table and from the sentences for token tagging and language-model windows; the Studio Debugger's first batch shows these lengths. Two things are now refused that ran before: a token table whose row has a token after a pad (padded at the front, or a pad inside the text) stops the run naming the role and the row; a Tokenizer **Pad value** that is a real token's id (such as [UNK]'s) stops the Tokenizer, since padding and that token read the same. A row with no tokens reads as one token, with one warning per role. The NER Sequence Builder's `sequence_length` column holds each sentence's real tokens (it held the padded length). No trained result changes yet: the layers read the lengths in the next steps.
