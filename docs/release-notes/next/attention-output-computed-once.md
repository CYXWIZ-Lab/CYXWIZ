kind: fixed
area: training
page: reference/nodes/attention/multi-head-attention.md

**Multi-Head Attention computes its output once.** On the ArrayFire path (every device without a fused attention provider, and the projections around a fused one), the layer meant to finish its output projection, and in the backward pass its returned gradient and bias gradients, before handing them on, but it finished a copy: the next layer computed the last steps of the projection (adding the bias and reshaping) again, and the residual sum and bias sums of the gradients were computed again when read. They are now computed once. Results do not change.
