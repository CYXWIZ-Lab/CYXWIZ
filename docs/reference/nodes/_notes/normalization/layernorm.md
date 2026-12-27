## Layer norm or RMS norm

**Normalization** chooses what the node computes, with the last dimension's
values `x`:

| Choice | Output | Weights |
| --- | --- | --- |
| **Layer norm** | `(x - mean) / sqrt(variance + eps) * gamma + beta` | A scale and a bias |
| **RMS norm** | `x / sqrt(mean(x²) + eps) * gamma` | A scale |

They match PyTorch's `nn.LayerNorm` and `nn.RMSNorm`. With **Elementwise
Affine** off, neither has weights.

Use **RMS norm** for the norm after the last block of a Llama, Qwen or SmolLM
style model, whose blocks use it too (the **Transformer Decoder**'s own
**Normalization**). To load a published model, take **Epsilon** from
`rms_norm_eps` in its `config.json`: another value changes the scores.

Code export writes RMS norm for PyTorch and PyCyxWiz. TensorFlow and Keras
export refuse a graph that uses it.
