# Reward terms written in Python

Three rewards for a robot that should stand or walk, as a bundle the Engine
loads. Copy one to start your own.

Licensed under the Apache License 2.0 (the SDK's `LICENSE` and `NOTICE`).

| Term | What it gives each copy | Shows |
|---|---|---|
| Target height | 1 - \|height - target\| | A quantity and a setting |
| Speed match | exp(-((speed - target) / width)^2) | A bounded reward that falls smoothly |
| Action cost | The mean squared action | Reading the action; a cost by a negative weight |

| File | What it is |
|---|---|
| `locomotion_rewards.py` | The three terms; run it to write the bundle again |
| `nodes/locomotion-rewards.cyxnode/` | The bundle the Engine reads (`node.json` and `node.py`) |
| `check_rewards.py` | Compares each term with numbers worked out by hand |

## Use them in the Engine

You need a loaded plugin whose environment takes its task from the graph, and
a graph that trains on it: see
[Build a task from nodes](../../../docs/usage/rl_task_nodes.md).

1. Copy `nodes/locomotion-rewards.cyxnode` into your project's `nodes/`
   folder.
2. On the **Rewards** node, select **+ Add a term** and pick **Target
   height** under **From Python bundles**.
3. In **Properties**, select **Approve code...**, read the code and approve
   it.
4. Pick the term's **body**: the position of your robot's trunk, from the
   environment's quantities. Set the **target** to the height it stands at.
5. **Train**. The dashboard lists the term with its part of the return.

## Check them without the Engine

    python check_rewards.py <folder holding pycyxwiz> [<folder of its DLLs>]

How to write one: [docs/sdk/guides/reward-terms.md](../../../docs/sdk/guides/reward-terms.md).
