---
title: Join a training group
description: "Run a server node as a member of a training group by hand: what it needs, how to start it, what its log says, and what a group's graph must be."
type: how-to
area: remote
audience: operator
status: experimental
since: 1.0.8
owner: remote
last_reviewed: 2026-12-17
related:
  - training-in-rounds.md
  - ../server-and-cloud/server-node/run-a-server-node.md
  - ../server-and-cloud/server-node/install.md
  - limits.md
---

Use this to make a [server node](../server-and-cloud/server-node/index.md)
train with other nodes in a group, on machines you control. How a group
trains is in [Training in rounds](training-in-rounds.md).

## What you need

- The address of the group's coordinator (`HOST:PORT`, or
  `https://HOST:PORT`), from whoever runs the group.
- This node's ticket for the group, in a file only you can read.
- The job's data parts. The coordinator names each part either as a file in
  CyxCloud, which the node fetches through the front door with the job's
  access token, or as a path on the node. A relative path is read from the
  node's working folder, so each machine can keep the parts in its own
  place. Parts from CyxCloud are kept in the node's data folder
  (`CYXWIZ_NODE_DATA_DIR`, under `groups/<group>`) while the node is in the
  group, fetched once each, checked against the SHA-256 the job gives, and
  deleted when the node leaves the group.
- A verified compute device, as for any training job: run `--verify-devices`
  and then `--doctor` (see [Build and install a server node](../server-and-cloud/server-node/install.md#check-it)).

## Start the node in a group

1. Save the ticket in a file readable by its owner only (`chmod 600 group.ticket`
   on Linux and macOS).
2. From the folder that holds the programs, start the daemon with the
   coordinator's address and the ticket file:

   ```powershell
   .\cyxwiz-server-daemon.exe --group-coordinator=coordinator.example:50061 --group-ticket-file=group.ticket
   ```

   Spaces and line ends around the ticket are ignored. `--group-ticket=` on
   the command line is refused: every user of the machine could read it in
   the process list.

The node still starts everything else it normally does. **While it is in a
group it takes no other training job**: a job sent to it is answered with
"This node is training in a group and takes no other job until the group
ends". When the group ends the node serves as before.

## Read the log

| Line | Meaning |
| --- | --- |
| `joining the group at ...` | The node is trying to reach the coordinator. It retries, waiting a little longer each time (up to 30 s), until it answers or the node is stopped. |
| `joined group ... as worker N` | The ticket was accepted. |
| `model built (... values exchanged, layout ...); warm-up ...` | The model is built on this node's device and a few steps were timed; the coordinator works out the node's speed from that. |
| `link to the coordinator: up ... Mbit/s, down ... Mbit/s, round trip ... ms` | The coordinator measured this node's connection on its side. |
| `data part N fetched from CyxCloud (B bytes)` | A part this node had not fetched before; later rounds reuse it. |
| `round R: S steps, N samples, loss L, update sent in T s` | One round done and its change accepted. |
| `round R: the update was not taken: ...` | The coordinator refused the change, with the reason. The node goes on with the next round. |
| `Group finished: ...` | The job ended (completed, or a limit was reached). |
| `Removed from the group: ...` | The coordinator took this node out, with the term it no longer met: for example it is slower than the group allows, its link is, or it missed two rounds in a row. Being slower than the group is not a fault of the node. |
| `Could not go on: ...` | This node stopped: the ticket was refused, the model could not be built, the data could not be read, or training failed. The coordinator is told. |

## Stop the node

Press Ctrl+C, or stop the daemon. The round in progress ends, the node tells
the coordinator it is leaving, and shuts down. The group goes on without it
if it still has enough members.

## What a group job's graph must be

The node refuses these when it builds the model, with the reason:

- More than one Data Input, or a graph on several named inputs. The
  coordinator owns validation.
- A token column that holds text, or a token-tagging graph. A language model
  trains in a group on token windows (the Tokenize step's output), which
  carry their vocabulary with them.
- Labels stored as text, or numbers that are not the model's class numbers
  (1 to 4 for four classes, -1 and +1 for a binary loss): each part of the
  data would number them its own way. Store class numbers counted from 0.
  A part whose rows hold a class number past the model's is refused when its
  round starts.
- Cross Entropy with `class_weight=balanced`: every node would weigh the
  classes by its own rows. Give manual weights, or none.
- A learning-rate schedule that waits for the validation loss
  (ReduceLROnPlateau). Schedules by epoch or by step are fine.
- Normalize measured on the training rows: every node would measure its own
  rows. Give Normalize fixed values.
- The preference step (Preference Pair Loss), a learning-rate range test, or
  a warm start from a checkpoint named in the graph.
- Anything that does not train each leased row once, in order: the Data
  Loader's class balancing, the Pair / Triplet Dataset Builder, a time
  series, or data that already carries its own training, validation and test
  marks (a pipeline run's output; give the group the data before its split).
  A round reports which rows it trained, so the coordinator can lease the
  rest again.
- Embedding Output: every node would write its file after every round.

A graph whose Data Loader has no model seed trains, but its rounds cannot be
reproduced; the log says so.

## If something goes wrong

| Seen | Cause and fix |
| --- | --- |
| `--group-coordinator and --group-ticket-file go together` | Give both or neither. |
| `Group ticket: ...` | The ticket file is missing, empty, or readable by others. |
| `The group did not take this node: this ticket is not one of the group's` | The ticket is not in the coordinator's job. |
| `The group did not take this node: this node built another model than the group's` | This node has another graph or another node version than the group's first node. |
| `data part N from CyxCloud is not the file the job names (its SHA-256 differs)` | The file in CyxCloud is not the one the job was made for. Make the job file again from the current parts. |
| A CyxCloud error naming the gateway (token, file, unreachable) | The access token in the job has expired or does not cover the file, or the node cannot reach the front door. Check with the CyxCloud CLI from the node. |
| `the leased file could not be read: ...` | The path does not exist on this machine. Use a share every node can reach at the same path, or a relative path under each node's working folder. |
| `round_device_changed` | The node's compute device was changed while it was in a group. Restart the node; it joins again and goes on. |
