kind: changed
area: training
page: concepts/gpu-providers.md

Short OpenCL training runs can now avoid the first BLAS initialization delay for small Dense layers. For up to 64 planned batches across all epochs, ArrayFire can multiply and sum directly on the GPU when the batch, input and output widths are each at most 16. Larger jobs keep the usual matrix products. The first run can still compile new kernels. The order of floating-point additions can change the last few digits of the result.

Dense layers now check the shape of loaded weights, require a successful forward pass before backward, and reject gradients that do not match the output shape.
