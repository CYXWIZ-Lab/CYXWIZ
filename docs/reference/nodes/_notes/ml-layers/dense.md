## On a CUDA GPU

In training on a CUDA GPU with the NVIDIA provider (the CUDA GPU pack),
Dense layers that follow each other run together: the Dense layers of a
chain, with the activation right after each one, are one fused call of the
provider's small-network kernels forward and one backward, instead of
several GPU launches per layer. This is experimental: the Engine shows it
and never requires it.

```text
Flatten -> Dense -> ReLU -> Dense -> Tanh -> Dropout -> Dense -> Softmax
           '------ one fused call ------'              '- one -'
```

- A chain holds up to 8 Dense layers. The activations it takes are ReLU,
  Leaky ReLU, ELU, SELU, GELU, Swish, Tanh and Sigmoid, one after each Dense
  layer (Leaky ReLU and ELU with one slope or alpha per chain). Any other
  layer (Dropout, a normalisation, Softmax, Mish, ...) ends the chain.
- The provider takes inputs up to 1,024 wide and layers up to 512 wide. A
  wider layer runs on ArrayFire, with the provider's reason.
- A chain stops before one call would pass 8,000,000 rows x weights (the
  batch's rows times the sum of inputs x units over its Dense layers):
  past it the fused kernels' lead fades, and on a GTX 1050 Ti ArrayFire was
  as fast at 13,000,000 and twice as fast at 17,000,000. A single Dense
  layer above it runs on ArrayFire with the reason
  `dense_chain_above_ceiling`.
- Validation, testing and inference run the layers one by one, and so do the
  training steps while the Studio Debugger or a layer capture watches the
  layers. The Dense layers of a branched graph, and a Dense layer over a
  sequence, run on ArrayFire.

Compile's report and the run's compute path say, for each Dense layer,
whether it ran fused and, when not, why. On the CPU, OpenCL and oneAPI every
Dense layer runs on ArrayFire, as before. See
[What runs on my hardware](../../compute-paths-by-device.md) and
[What runs where on a GPU](../../../concepts/gpu-providers.md).
