---
title: Training in rounds on a group of nodes
description: How several server nodes train one model together in rounds, what each node sends, and how the results are checked against PyTorch.
type: explanation
area: remote
audience: user
status: experimental
since: 1.0.8
owner: remote
last_reviewed: 2026-12-17
related:
  - index.md
  - join-a-training-group.md
  - limits.md
  - ../server-and-cloud/server-node/index.md
---

> **Experimental.** Group training runs between machines you control, joined
> by hand. The Engine does not start a group, and the CyxWiz platform does
> not place nodes in groups yet.

A group is several [server nodes](../server-and-cloud/server-node/index.md)
training one model together. The nodes can differ in speed, memory and
graphics device, and can be joined over ordinary home or office networks.
Renting one node and training on it (**Deploy > Connect to Server...**)
works as before; see [Run a remote job](run-a-remote-job.md).

## Why rounds

Exchanging the model after every training step, as data-centre systems do,
would spend most of the time on the network at home-network speeds. A group
trains in **rounds** instead, the approach of DiLoCo (Douillard et al., 2023,
arXiv:2311.08105) and INTELLECT-1 (Prime Intellect, 2024, arXiv:2412.01152):

1. Every node starts the round from the same model.
2. Each node trains on its own share of the rows until the round's time or
   step budget is used. A faster node simply takes more steps.
3. Each node sends the change it made (its model at the start minus its
   model at the end), encoded compactly. The group's coordinator combines
   the changes, weighted by how much data each node trained on, and applies
   them to the model.

The model crosses the network once per round, not once per step. A node
that drops out misses that round only. Training stays in 32-bit floating
point, the type every supported device has.

## What a node keeps between rounds

A node builds the job's model, loss and optimizer once and keeps them for
the whole group. Its optimizer state (Adam's moments, for example) stays on
the node. The coordinator owns validation, checkpoints and when to stop: a
round runs no validation and saves no checkpoint.

- **Learning rate.** A schedule on the optimizer node follows the group's
  progress, not one node's own step count, so every member is at the same
  point of the schedule whatever its speed.
- **Randomness.** Each node mixes its number in the group into the graph's
  model seed, so the members do not draw the same dropout masks, while one
  node's rounds stay reproducible.
- **Classes.** Labels must already be the model's class numbers, counted
  from 0. Every round reads them as the node's first part did, so a part
  holding only some classes numbers them like every other part. What a
  group's graph must be is in
  [Join a training group](join-a-training-group.md#what-a-group-jobs-graph-must-be).
- **Statistics.** BatchNorm's running mean and variance are part of the
  exchanged state, as weights are; values of frozen layers are sent once, as
  part of the starting model, and not with every change.

## Checks on each change

A change that holds a value that is not a finite number is refused. The
other changes are compared by size per training step, so a fast node is not
mistaken for a faulty one.

## How it is checked

A PyTorch reference of the round algorithm defines the expected results,
and the Engine's implementation must match it, as single-node layers do:

- `cyxwiz-engine/tests/computation_truth/reference/round_training_reference.py`
  and `generate_round_training_fixtures.py` write
  `tests/computation_truth/fixtures/round_training_pytorch.json`.
- `test_round_update_codec` checks the change encoding against those
  fixtures; `test_model_state_layout` checks the order and kinds of the
  exchanged values; `test_round_training_session` trains rounds, a BatchNorm
  model included, against the reference.
