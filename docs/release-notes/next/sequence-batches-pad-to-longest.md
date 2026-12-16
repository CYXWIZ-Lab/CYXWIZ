kind: changed
area: training
page: concepts/padded-token-rows.md

Token tagging and language-model batches (token windows, supervised fine-tuning, preference pairs) are padded to their longest row instead of the full context: a batch of short examples is built, run forward and backward at its own length. Supervised fine-tuning with examples far shorter than **Max length** trains in a fraction of the time per epoch, with the same loss and gradients (the padded targets are not counted, and no real token reads a later pad). A preference pair's chosen and rejected windows share the longer one's length. A model with a layer that reads the padded steps (a Flatten, a Dense over the steps, a Cross Attention, a recurrent layer without Return Sequences) keeps every batch at the full length, and the run log names the layer. The batch count, shuffling, resume and drop_last are unchanged.
