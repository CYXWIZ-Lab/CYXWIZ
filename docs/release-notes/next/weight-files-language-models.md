kind: added
area: training
page: user-guide/training/start-from-pretrained-weights.md

A **Transformer Decoder** (or a **Cyx Transformer Decoder**) can take its weights from a published language model's file. The names those files use (`self_attn.q_proj`, `mlp.gate_proj`, `input_layernorm` and the like) are matched, and models with fewer key/value heads than heads fit too. Before, only PyTorch's own packed attention weights were recognised, so every block of such a file started fresh.
