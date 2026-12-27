kind: added
area: graph-editor
page: reference/nodes/normalization/layernorm.md

**The LayerNorm node can do RMS normalization.** Its new **Normalization** setting has **Layer norm** (the default, as before) and **RMS norm**, which has a scale and no bias. Llama, Qwen and SmolLM style models end with one, so their whole network can be built from nodes: SmolLM2-135M-Instruct with its published weights gives PyTorch's most likely token at every position of our test prompts. PyTorch and PyCyxWiz export write it.
