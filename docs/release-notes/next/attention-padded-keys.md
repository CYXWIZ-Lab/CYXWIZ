kind: changed
area: training
page: usage/text.md

Multi-Head Attention (not causal), Transformer Encoder and Linear Attention (not causal) on padded token rows now give the padded keys no attention, as PyTorch's `key_padding_mask` / `src_key_padding_mask`: each row's real tokens give what the row gives alone, whatever the padding. Before, every row attended to its padding, so a result depended on how much padding the batch had. **Results change** for transformer and attention text classifiers and encoders on padded rows. Causal attention (language models, the Transformer Decoder) is unchanged: it needs no key mask. Attention over padded keys runs ArrayFire's masked path on the chosen device instead of the GPU providers' fused kernels for now. The PyTorch export passes the masks (`key_padding_mask=`, `src_key_padding_mask=`).
