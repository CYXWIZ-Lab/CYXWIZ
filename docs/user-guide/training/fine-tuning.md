---
title: How fine-tuning works
description: What fine-tuning does, what a run can start from, how much of the model to train, the memory it needs and what to do when it goes wrong.
type: explanation
area: training
audience: user
status: experimental
since: 1.0.8
owner: training
last_reviewed: 2026-12-27
related:
  - start-from-pretrained-weights.md
  - freeze-layers.md
  - fine-tune-language-models.md
  - checkpoints-and-early-stopping.md
---

Training from scratch starts with random weights and needs a lot of data.
Fine-tuning starts with a trained model and trains it a little more on your
data. A network that learned to see on a million photos already knows edges,
fur and eyes, so teaching it "cat or dog" takes minutes.

This page explains how fine-tuning works, what you can start from and how to
choose the settings. The step-by-step guides are linked at the end.

## How it works

1. **Load** the published weights into a graph with the same layers.
2. **Replace** the last layer (the head) when your task has other answers: a
   file trained on 1,000 classes, your 2.
3. **Freeze** the layers that should stay as they are.
4. **Train** the rest with a small learning rate, so the old knowledge is
   adjusted and not wiped out.

## Decide whether to fine-tune

| You want the model to | Do this |
| --- | --- |
| Recognise your own classes of images, sounds or rows | Fine-tune |
| Answer in a certain style or format | Fine-tune a language model |
| Know facts that change, such as your documents | Search them and give the model the page that answers; training teaches behaviour well and facts badly |
| Do something a good prompt already gets right | Neither |

## What you can start from

Double-click the **Data Loader**, open the **Checkpoints** tab and set
**Start from**.

| You have | Choose |
| --- | --- |
| A PyTorch file (`.pth`, `.pt`) or a `.safetensors` file | **A weights file**. Layers are matched by name and shape; a layer that does not fit starts fresh |
| A model you trained in the Engine | **A checkpoint of an earlier run**. The graph must be exactly the same model |
| ResNet-18, MobileNetV2 or MobileNetV3 Small from torchvision | Its graph in the **Patterns** panel, then **A weights file** |
| A published language model (its folder, with `config.json`) | **File > Open Model File...**, then [import it](import-a-published-language-model.md) and **Open its graph** |
| Your own PyTorch image network | `scripts/examples/torch_to_cyxgraph.py` writes its graph; it names any layer it cannot convert |
| Word vectors in a text file | The **Embedding** node's **Pretrained Weights** |

A layer takes the entries of the file that start with its node's name: the
node `layer1.0.conv1` takes `layer1.0.conv1.weight`. Name the nodes as the
file does and give them the same sizes and the same **Bias**.

Compile (F7) and read **What the file gives this graph** before you train.
**Match report** lists every layer and says why one starts fresh. A run stops
when no layer matches, but when only half of them match it trains with the
other half random.

## Choose how much to train

| Train | When | Command |
| --- | --- | --- |
| Only the head | Little data, or a first try | **Nodes > Freeze > Freeze every layer loaded from the file** |
| The last few layers | The head alone is not good enough | **Nodes > Freeze > Freeze all but the last N layers...** |
| Everything | Enough data, with a very small learning rate | **Nodes > Freeze > Unfreeze all** |

Two runs often work best: the head alone first, then everything, started from
the first run's `best` checkpoint with a lower learning rate.

The example graph `examples/cyxgraph/cats_dogs_resnet18_finetune.cyxgraph`
does this with ResNet-18 on 25,000 cat and dog photos (GeForce GTX 1050 Ti):

| Run | Weights trained | Epochs | Test accuracy |
| --- | --- | --- | --- |
| The head only | 513 | 3 | 86.29 % |
| Then everything, learning rate 0.0001 | 11,177,025 | 3 | 92.60 % |
| For comparison: a smaller network from random weights | all | 20 | 92.64 % |

## Fine-tune a language model

A language model you trained in the Engine, or a
[published one you imported](import-a-published-language-model.md), can be
fine-tuned on prompts and answers. [Fine-tune a language model](fine-tune-language-models.md) has the
steps; these points decide whether it works:

- **The same vocabulary.** With another one, every word gets another number
  and the model reads nonsense.
- **Only the answer is trained.** The **Text Tokenizer**'s **Response column**
  does that; the prompt is context.
- **The same chat format** in training and in use.
- **A learning rate** 10 times or more below the first training's.
- **Read the answers**, not only the loss.

To teach the model to prefer one answer over another, add a **Rejected
column** and train with **Preference Loss (DPO)**.

## Check that it fits in memory

Training runs in Float32. For each weight, count about 4 bytes when its layer
is frozen and 16 bytes when it is trained with Adam or AdamW: the weight, its
gradient and two optimizer values. One frozen layer at a time needs its
gradient for a moment, so add 4 bytes for each weight of the largest one.

| Model size | All frozen | All trained |
| --- | --- | --- |
| 11 million weights (ResNet-18) | 45 MB | 0.18 GB |
| 135 million | 0.55 GB | 2.2 GB |
| 500 million | 2 GB | 8 GB |

These are estimates, and the batch comes on top. When a run does not fit,
freeze more layers, make the batch smaller and raise gradient accumulation,
or use smaller images or shorter text. DPO keeps a second copy of the model.

## When it goes wrong

| What you see | Likely cause | Try |
| --- | --- | --- |
| The first loss is as high as an untrained model's | The weights did not load | Read the match report |
| It gets worse as it trains | The learning rate is too high | Divide it by 10 |
| Training accuracy rises, validation falls | Too many trained layers for the data | Freeze more, or add data |
| It stays poor with only the head training | The frozen layers do not suit your data | Unfreeze the last layers |
| Images give poor accuracy | They are prepared differently from the first training | Use the same **Normalize** values: ImageNet's for torchvision's files |
| *Checkpoint shape mismatch for parameter ...* | The graph is not the checkpoint's model | Restore the sizes, or start from a weights file |

At the end, run **Train > Test > Run Test** (F8) on rows the model never saw and compare with
the model you started from: fine-tuning can make a model worse at what it
knew before.

## Limits

- Not every published language model can be imported;
  [Import a published language model](import-a-published-language-model.md#models-the-engine-can-build)
  says which.
- LoRA and other adapters are not supported.
- An **Embedding** that starts from a weights file or a checkpoint cannot be
  frozen. **Freeze Loaded Weights** applies to the node's own **Pretrained
  Weights** file.

## Related

- [Import a published language model](import-a-published-language-model.md)
- [Start from pretrained weights](start-from-pretrained-weights.md)
- [Freeze layers while fine-tuning](freeze-layers.md)
- [Use a published model's tokenizer](use-a-published-tokenizer.md)
- [Fine-tune a language model](fine-tune-language-models.md)
- [Checkpoints, early stopping and resume](checkpoints-and-early-stopping.md)
