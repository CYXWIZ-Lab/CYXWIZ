---
title: Write an ending term in Python
description: Say when an episode of a reinforcement learning task is over with your own Python, in a class the Engine asks in every step.
type: how-to
area: sdk
audience: plugin-developer
status: experimental
since: 1.0.8
owner: sdk
last_reviewed: 2026-12-16
related:
  - reward-terms.md
  - observation-terms.md
  - ../../usage/rl_task_nodes.md
---

Use this when an episode should end for a reason the plugin's own endings do
not have: two positions too close, a height that depends on another, several
conditions joined. You write it as a small Python class, and it becomes a kind
you pick on the **Ends** node.

It works as a reward term does: the same settings, the same `step`, the same
bundle and approval. Read [Write a reward term in Python](reward-terms.md)
first; this page has only what differs.

> Checked against plugin API 1.7.0 and pycyxwiz 0.2.0.
> The Python samples on this page run, in order, as one script
> (`scripts/docs/check_extension_docs.py` runs them).

```python
import pycyxwiz as cyx
from pycyxwiz import nodes
```

## 1. Write the term

An ending term is a plain class with one method, `ended(self, step)`. It says
for each copy of the environment whether its episode ends in this step:

```python
@nodes.ending_term(id="com.example.endings", name="TooLow", version="1.0.0",
                   description="Ends the episode when the body is lower than a height")
class TooLow:
    body = nodes.Quantity(size=3, description="Position of the body whose height counts")
    lowest = nodes.Param(float, default=0.7, min=0.0, description="The lowest height (m)")

    def ended(self, step):
        height = step[self.body].slice(1, 2, 3)       # the z column, one row per copy
        return height < self.lowest                   # 1 for a copy that ends, 0 for one that goes on
```

`ended` returns a `Tensor` of shape `[copies]` or `[copies, 1]` holding only 0
and 1. A comparison (`<`, `<=`, `>`, `>=`) gives exactly that. Join two with
`|` (either) and `&` (both):

```python
@nodes.ending_term(id="com.example.endings", name="LowOrAway", version="1.0.0",
                   description="Ends the episode when the body is low, or far from the start")
class LowOrAway:
    body = nodes.Quantity(size=3, description="Position of the body")

    def ended(self, step):
        place = step[self.body]
        return (place.slice(1, 2, 3) < 0.7) | (place.slice(1, 0, 1).abs() > 5.0)
```

Keep the brackets: `|` and `&` are read before `<` and `>`. Any other number
stops the run, so a distance returned by mistake is not taken for an ending.

## 2. What happens to a copy that ends

- The episode counts as **terminated**, like one the plugin's own ending
  ended: no reward follows it. The policy learns to avoid it when going on
  earns more than stopping, so with rewards that are only costs, add one for
  staying up. It is not counted as cut at the step limit, also when both fall
  in one step.
- Your reward terms are asked after the endings: `step.terminated` is 1 for a
  copy an ending in Python ended, so a fall can cost something.
- The plugin's own rewards of that step are those of a copy that goes on: it
  gave them before your ending was asked. A reward for staying up still pays.
- The copy starts its next episode in the same step, as after any ending.
- `step.terminated` and `step.truncated` in `ended` are the environment's own
  for this step, before any ending in Python.

When the plugin's own ending and one in Python are both true, the dashboard
counts the plugin's. Of two in Python, the one higher on the **Ends** node.

As with a reward, no random numbers and no memory of earlier steps: the Engine
asks twice in the first step, and stops when two answers differ. For "after
100 steps", use a quantity that counts the steps, such as `episode.steps`.

## 3. Try it without an environment

```python
check = nodes.check_term(TooLow)
print(check.passed)                                     # True

term = nodes.create(TooLow, {"body": "body/torso.position", "lowest": "0.7"})
position = cyx.Tensor.zeros([2, 3])
position.set(0, 2, 1.2)                                 # copy 0 stands
position.set(1, 2, 0.3)                                 # copy 1 has fallen
over = term.ended(nodes.Step(2, quantities={"body/torso.position": position}))
print(over.at(0, 0), over.at(1, 0))                     # 0.0 1.0
```

## 4. Use it in a task

1. Bundle it as a reward term is bundled, or make it with
   **Nodes > Make a Python node...** and the kind **Ending term**.
2. On the **Ends** node, select **+ Add a term** and pick yours under
   **From Python bundles**. The node may hold only terms in Python.
3. In **Properties**, pick its quantities and set its values.
4. Train. The RL Training Dashboard counts how many episodes ended by the
   term, by the name you gave it.

The environment's plugin must be able to start one copy again by itself. Cart
Pole does, and a plugin says so with `restarts_copies`
([plugin API reference](../plugin-api-reference.md)).

## If something goes wrong

The messages are those of a reward term, beginning with **Ending** instead of
**Reward**. Two are about endings only:

| Message | Cause |
|---|---|
| `it gave 0.5 for copy 2 ... An ending gives 1 for a copy it ends and 0 for one that goes on` | The answer is a number, not a yes or no: return a comparison |
| `takes no ending in Python: its plugin cannot start one copy again by itself` | The environment's plugin does not support it. Use the plugin's own endings |
