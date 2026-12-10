kind: fixed
area: training
page: user-guide/training/labels-and-targets.md

Token tagging now pads the tags with the loss's `ignore_index`, as language models already did. An NER Sequence Builder or Data Loader `ignore_index` that differed from the Cross Entropy or NLL loss's (for example `-1` beside `-100`) filled the padding with a class the loss refused at the first batch with an NLL loss or a run made in code; the run now trains with the padding ignored, with the same losses and token metrics as when both say `-100`. The builder's value is used when the loss sets none. A saved model records the value training used. Run Test of a language model refuses a graph whose `ignore_index` changed since the model trained.
