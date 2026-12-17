---
title: The canvas while a graph trains
description: What the lights, colours, tags and readout on the CyxWiz Studio canvas show during a model or RL training run.
type: explanation
area: graph-editor
audience: user
status: experimental
since: 1.0.8
owner: graph-editor
last_reviewed: 2026-12-16
related:
  - canvas.md
  - ../training/train-and-watch.md
  - ../training/freeze-layers.md
  - ../../usage/rl_training.md
---

While a graph trains, the **CyxWiz Studio** canvas shows where the run's
data goes: small lights run along the links of the training path, and the
links carry the run's own numbers. The Training Dashboard keeps the full
history; the canvas shows the run at a glance.

## What moves where

A run goes round a steady cycle on the canvas:

1. **Forward**, in green: lights run from the Data Loader through the model
   to the loss, and from the loss to the optimizer. The labels run straight
   to the loss.
2. **Back**, in amber: lights run back from the loss on the links where
   gradients flow, and the nodes they pass through glow. Gradients flow only
   from the first layer that learns onward: a Normalize in front of the
   first Dense stays green, a ReLU between two Dense layers turns amber.
   Labels never carry gradients.

Links off the training path (an Output, a scheduler, a branch the loss does
not reach) keep their usual colour and do not move.

An RL graph runs the same way: observations go forward from the
Environment through the policy and value networks to the learner (PPO, SAC,
TD3 or DQN), the rewards and episode ends go to the learner, then the
gradients come back through the networks.

The cycle is about 4.4 seconds for a model and 6 seconds for RL. It is not
the run's own speed: a run does many batches a second, far too fast to
follow. The lights show the direction; the tags show the run's numbers.

A PPO run whose updates are slow enough to see (a collect and a learn
taking two seconds or more) is followed as it goes: the lights run forward
while it collects its rollout and back while it learns from it. SAC, TD3
and DQN learn between their steps, too often to show, so they keep the
cycle.

## Nothing false

The canvas shows gradients only where something learns:

- Frozen layers do not learn: no amber on the links between a frozen layer
  and the next layer that learns. A fully frozen model shows its data going
  forward only. See [Freeze layers](../training/freeze-layers.md).
- SAC, TD3 and DQN collect steps before they learn. Until the run reports
  its first gradient step, their links show data going forward only.
- While a model run scores its validation part after an epoch, or its test
  part after training, the links show the data going forward only, and the
  Data Split's link to the Data Loader reads `Validation part` or
  `Test part`.
- While the run is paused, waits for another run's GPU, or prepares its data
  before the first batch, everything holds still.

## The tags and the readout

| Link | Tag |
| --- | --- |
| Data Input to the next step | The rows the Data Input loaded, such as `56,000 rows` |
| Data Split to the Data Loader | The part the run reads: `Train part`, `Validation part` or `Test part` |
| Into or out of a layer | The batch shape the latest compile gives it, such as `64 x 784` |
| Between the Data Loader and the first layer | The batch the model takes, such as `64 x 784`, when no step on the way changes its shape |
| Labels to the loss | The labels in a batch, such as `64 labels` |
| Loss to the optimizer | The run's latest loss, such as `loss 0.0879` |
| Environment to the networks | Copies by observation size, such as `16 x 17` |
| Policy Head to the learner | The number of actions |
| Value Head or Q Head to the learner | `state value`, `action value`, or for DQN the action values |
| Environment to the learner | `rewards, episode ends` |

Under the loss, a readout gives the run's accuracy as the Training Dashboard
does, or its mean absolute error for a regression loss. Under the RL
learner, it gives the mean return over the last 100 episodes once an episode
has ended. A link whose fact the Engine does not know has no tag (a Data
Input not loaded yet has no rows); a graph with more than one loss, or with
a loss from an extension, has no readout.

A tag on a link too short for it sits under the link. When you zoom out so
far that the tags would be too small to read, they hide.

## Turn it off

In **Preferences > Studio**, under **Canvas**:

- **Animate the canvas while training** (on by default). Off, the links of
  the training path take the running colour and hold still.
- **Show values on the wires** (on by default). Off, no tags and no
  readout.

## Hover a link

During a run, the hover on a link says in one line what moves on it, such
as "Data going forward, then its gradients coming back", beside the
compile's own hover. During a model run, the node the run works in shows
its stage under it. The minimap's links take the running colour.

## Limits

- The rows are the Data Input's as loaded, before any step after it.
- The tags follow the latest compile: after an edit they show what that
  compile knew.

## Related

- [Train a model and watch it](../training/train-and-watch.md)
- [Training a policy](../../usage/rl_training.md)
- [Move around the canvas](canvas.md)
