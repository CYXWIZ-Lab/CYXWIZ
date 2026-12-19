---
title: Write an observation term in Python
description: Give a policy more to see with your own Python, in a class whose numbers follow the environment's own observation in every step.
type: how-to
area: sdk
audience: plugin-developer
status: experimental
since: 1.0.8
owner: sdk
last_reviewed: 2026-12-16
related:
  - reward-terms.md
  - ending-terms.md
  - python-nodes.md
  - ../../usage/rl_task_nodes.md
---

Use this when a policy needs to see something the plugin's own observations do
not have: the way to a target, two positions compared, a number scaled to the
range the network learns from. You write it as a small Python class, and it
becomes a kind you pick on the **Observations** node.

It works as a reward term does: the same settings, the same `step`, the same
bundle and approval. Read [Write a reward term in Python](reward-terms.md)
first; this page has only what differs.

> Checked against plugin API 1.8.0 and pycyxwiz 0.2.0.
> The Python samples on this page run, in order, as one script
> (`scripts/docs/check_extension_docs.py` runs them).

```python
import pycyxwiz as cyx
from pycyxwiz import nodes
```

## 1. Write the term

An observation term is a plain class with one method, `observe(self, step)`.
Its decorator says with `size` how many numbers it gives per copy of the
environment:

```python
@nodes.observation_term(id="com.example.senses", name="WayToTarget", version="1.0.0", size=3,
                        description="Where the target is from the body")
class WayToTarget:
    body = nodes.Quantity(size=3, description="Position of the body that goes there")
    target = nodes.Quantity(size=3, description="Position to go to")

    def observe(self, step):
        return step[self.target] - step[self.body]    # x, y and z, one row per copy
```

`observe` returns a `Tensor` of shape `[copies, size]`, or `[copies]` when
`size` is 1. The numbers are what the policy gets, with no weight: scale them
yourself when they are far from the range -1 to 1.

Join several columns with `cyx.Tensor.cat`:

```python
@nodes.observation_term(id="com.example.senses", name="LeanAndPush", version="1.0.0", size=2,
                        description="An angle in half turns, and the copy's first action")
class LeanAndPush:
    angle = nodes.Quantity(size=1, description="The angle, in radians")

    def observe(self, step):
        first = step.action.slice(1, 0, 1)            # one column, however many motors there are
        return cyx.Tensor.cat([step[self.angle] * (1.0 / 3.14159265), first], 1)
```

`step.action` has one column for each number of the action. A term that takes
all of them gives a different `size` in an environment with more motors, so
take the columns you need.

## 2. The start of an episode

The policy needs an observation before it acts for the first time. The Engine
asks your term for that one too, with a step in which nothing happened yet:
`step.action` is zeros, and `step.terminated` and `step.truncated` are zeros.
The quantities and `step.observation` are the new episode's first.

In the step that ends an episode, the term is asked twice: once for the state
the episode ended on, and once for the first state of the next one. Because a
term remembers nothing, this needs no code from you.

`step.observation` holds the environment's own numbers only, never those of a
Python term.

As with a reward, no random numbers and no memory of earlier steps: the Engine
asks twice at the first reset and in the first step, and stops when two
answers differ. Store no reference to the step. Its values expire when
the group finishes, including when another term raises an exception.

## 3. Try it without an environment

```python
check = nodes.check_term(WayToTarget)
print(check.passed)                                     # True

term = nodes.create(WayToTarget, {"body": "body/hand.position", "target": "body/cup.position"})
hand, cup = cyx.Tensor.zeros([1, 3]), cyx.Tensor.zeros([1, 3])
cup.set(0, 2, 0.5)                                      # the cup is half a metre above the hand
way = term.observe(nodes.Step(1, quantities={"body/hand.position": hand, "body/cup.position": cup}))
print(way.at(0, 2))                                     # 0.5
```

## 4. Use it in a task

1. Bundle it as a reward term is bundled, or make it with
   **Nodes > Make a Python node...** and the kind **Observation term**.
2. On the **Observations** node, select **+ Add a term** and pick yours under
   **From Python bundles**. Keep at least one of the plugin's own terms on the
   node: the plugin needs something to observe.
3. In **Properties**, pick its quantities.

The task then observes `size` more numbers, after the plugin's own, and the
policy's network gets that many more inputs. A policy trained with the term
needs it to play: keep the bundle with the policy.

## If something goes wrong

The messages are those of a reward term, beginning with **Observation**
instead of **Reward**. Two are about observations only:

| Message | Cause |
|---|---|
| `observe gave a Tensor of shape [4, 2]; it must give 3 numbers per copy` | The answer and `size` disagree: change one of them |
| `The policy was trained on 10 observed values; the environment now gives 9` | The term's `size` changed since the policy was trained. Put the old code back, or train again |
| `The task observes only Python terms` | Add one of the plugin's own terms to the Observations node |
