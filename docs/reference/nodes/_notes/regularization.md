---
redirect_from:
  - ../../../usage/regularization.md
related:
  - ../../../user-guide/training/losses-and-optimizers.md
  - training.md
---

## Penalty nodes

[L1 Regularization](../regularization/l1-regularization.md),
[L2 Regularization](../regularization/l2-regularization.md) and
[Elastic Net](../regularization/elastic-net.md) add a penalty on the model's
parameters to the training loss. Wire one between the loss and the
optimizer:

```text
Data -> Dense ... -> MSE / Cross Entropy ... --Loss--> L2 Regularization --Loss--> SGD / Adam ...
```

The penalty covers every trainable parameter, weights and biases, as
`model.parameters()` does in PyTorch. Only the learned scale and bias of a
[Paired Embeddings](../ml-layers/paired-embeddings.md) are left out: a
penalty would pull the scale towards 1.

| Node | Loss term | PyTorch |
| --- | --- | --- |
| L1 Regularization | lambda x sum(\|w\|) | `loss + lam * sum(p.abs().sum() for p in model.parameters())` |
| L2 Regularization | lambda x sum(w^2) | `loss + lam * sum(p.pow(2).sum() for p in model.parameters())` |
| Elastic Net | lambda x (l1_ratio x sum(\|w\|) + (1 - l1_ratio) x sum(w^2)) | the two terms above, weighted |

Elastic Net with `l1_ratio` 1 is L1 Regularization; with 0 it is L2
Regularization.

### How it trains

Each optimizer step adds the penalty's gradient to every parameter's
gradient: `lambda x sign(w)` for L1 (0 at w = 0, as torch), `2 x lambda x w`
for L2. It is added once per step, after gradient accumulation and before
gradient clipping, which is where torch's `(loss + penalty).backward()`
puts it.

- The training loss the Engine reports is the data loss; the penalty is not
  added to it, and validation and test losses never include it.
- L2 and weight decay: with SGD, L2 Regularization with `lambda` equals the
  optimizer's `weight_decay = 2 x lambda`. With Adam the penalty goes
  through the moment estimates, so it is not the same as Adam's
  `weight_decay`; AdamW's `weight_decay` is decoupled from the loss
  altogether. Using both is allowed: they add up.

Example: SGD with learning_rate 0.0625 and L1 Regularization lambda 0.05
moves every weight 0.003125 towards 0 on each step, on top of the data
gradient.

### Weight decay on SGD

The [SGD](../training/sgd.md) node has its own **Weight Decay**
(`weight_decay`, 0 = off): it adds `weight_decay x weight` to each gradient
before the momentum, as `torch.optim.SGD` does. **Weight Decay Exclude**
`norms_and_biases` leaves every 1-D tensor (biases, normalization scales)
out, the usual choice for CNNs with BatchNorm. The learned scale and bias of a
[Paired Embeddings](../ml-layers/paired-embeddings.md) never decay, whatever
the setting says. **Nesterov** steps along
`gradient + momentum x velocity` instead of the velocity; it needs momentum
above 0. A common CNN recipe: learning_rate 0.1, momentum 0.9, Nesterov on,
weight_decay 0.0005.

### Rules the compiler checks

Each refusal is reported on the regularization node:

- The node sits on the wire from the training loss to the optimizer: the
  loss's output into its **Loss** input, its **Loss** output into the
  optimizer's **Loss** input.
- One regularization node per loss; Elastic Net combines L1 and L2.
- `lambda` is a number from 0 to 1000000; `l1_ratio` from 0 to 1.

The PyTorch code export writes the penalty into its example training loop
(`loss = loss + 0.01 * sum(p.pow(2).sum() for p in model.parameters())`);
the TensorFlow and Keras exports do not write it. A compiled graph per node
(none, L1, L2, Elastic Net) is trained for six SGD steps and every parameter
is compared with torch's, to 1e-6.

[Dropout](../regularization/dropout.md) regularises differently: it is a
layer of the model that zeroes a random share of its inputs while training.
