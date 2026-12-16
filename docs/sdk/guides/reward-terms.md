---
title: Write a reward term in Python
description: Reward a policy with your own Python, in a class the Engine runs inside every step of the environment, with settings and quantities you pick on the Rewards node.
type: how-to
area: sdk
audience: plugin-developer
status: experimental
since: 1.0.8
owner: sdk
last_reviewed: 2026-12-15
related:
  - observation-terms.md
  - ending-terms.md
  - python-nodes.md
  - ../../usage/rl_task_nodes.md
  - ../../usage/extension_nodes.md
---

Use this when a task is missing a reward the plugin behind it does not have:
you write the arithmetic as a small Python class, and it becomes a kind you
pick on the **Rewards** node beside the plugin's own.

> Checked against plugin API 1.7.0 and pycyxwiz 0.2.0.
> The Python samples on this page run, in order, as one script
> (`scripts/docs/check_extension_docs.py` runs them).

```python
import pycyxwiz as cyx
from pycyxwiz import nodes
```

## 1. Write the term

A reward term is a plain class with one method, `value(self, step)`. It
answers with one number per copy of the environment:

```python
@nodes.reward_term(id="com.example.rewards", name="TargetHeight", version="1.0.0",
                   description="1 at the target height, less the further the body is from it")
class TargetHeight:
    body = nodes.Quantity(size=3, description="Position of the body whose height counts")
    target = nodes.Param(float, default=1.25, min=0.0, description="Target height (m)")

    def value(self, step):
        height = step[self.body].slice(1, 2, 3)      # the z column, one row per copy
        return 1.0 - (height - self.target).abs()    # one number per copy
```

| Part | Meaning |
|---|---|
| `nodes.Param(...)` | A setting, as a node has: see [Settings](python-nodes.md#5-settings-nodesparam). Read it as `self.target` |
| `nodes.Quantity(size, default, description)` | A setting that names something the environment measures. It is picked on the Rewards node, because the names belong to the environment. `size` is how many numbers per copy the term needs; leave it out for any |
| `value(self, step)` | Returns a `Tensor` of shape `[copies]` or `[copies, 1]` |

Do not declare a setting called `weight`: every reward has one already, and
the Engine multiplies your answer by it. Write what the term measures, and
make it a cost with a negative weight.

A term cannot subclass `Module` or `Loss`, and it has no gradient: the policy
learns from the number, not through it.

## 2. Read the step

One `step` holds all copies at once, so a term is arithmetic on whole
tensors. Do not loop over the copies.

| Read | Shape | What it is |
|---|---|---|
| `step[self.body]` | `[copies, size]` | A quantity, in its own unit |
| `step.action` | `[copies, action size]` | What the copies did (a discrete action: its index) |
| `step.observation` | `[copies, observation size]` | What the environment observed after the step |
| `step.terminated` | `[copies]` | 1 where an ending ended the episode in this step |
| `step.truncated` | `[copies]` | 1 where the step limit cut the episode in this step |
| `step.copies`, `step.seconds` | numbers | How many copies, and how long one step is |

Where an episode ended, every value is the one it ended on, not the new
episode's first.

```python
@nodes.reward_term(id="com.example.rewards", name="ActionCost", version="1.0.0",
                   description="The sum of the squared actions; give it a negative weight")
class ActionCost:
    def value(self, step):
        return (step.action * step.action).sum(1)


@nodes.reward_term(id="com.example.rewards", name="Fall", version="1.0.0",
                   description="1 in the step an ending ends the episode; give it a negative weight")
class Fall:
    def value(self, step):
        return step.terminated
```

Two rules keep a run repeatable: the same seed must give the same run.

- **No random numbers.**
- **No memory of earlier steps.** Do not keep the step or anything from it.

The Engine asks the first step of a run twice and stops when the two answers
differ. Each weighted reward and the final sum for each environment copy
must fit in a finite Float32 value. The Engine checks the sum after adding
all terms, so positive and negative contributions can offset one another.
If the sum is out of range, the error names the copy. Reduce the reward
scale or the weights before restarting.

## 3. Try it without an environment

`nodes.check_term` runs a term on a made-up step and says what is wrong:

```python
check = nodes.check_term(TargetHeight)
print(check.passed)                                     # True
print(nodes.check_term(ActionCost, action_size=4).passed)   # True
```

Make a step yourself to check the numbers:

```python
term = nodes.create(TargetHeight, {"body": "body/torso.position", "target": "1.0"})
position = cyx.Tensor.zeros([2, 3])
position.set(0, 2, 1.0)                                 # copy 0 is at the target height
position.set(1, 2, 0.25)                                # copy 1 has fallen
reward = term.value(nodes.Step(2, quantities={"body/torso.position": position})).reshape([2])
print(reward.at(0), reward.at(1))                       # 1.0 0.25
```

## 4. Bundle it

Terms are bundled like nodes, and one bundle may hold both. See
[Bundle the nodes](python-nodes.md#8-bundle-the-nodes) for the folder, the
file rules and `nodes.bundle(...)`, or let the Engine write it:

- **Nodes > Make a Python node...**, with the kind **Reward term**.
- **Run > Create node from script...** in the Script Editor, for a `.py` file
  of your own.

Both approve the code for you. A bundle from elsewhere runs only after you
approve it ([Python node bundles](../../usage/extension_nodes.md#python-node-bundles)).

## 5. Use it in a task

1. On the **Rewards** node, select **+ Add a term** and pick yours under
   **From Python bundles**.
2. In **Properties**, pick its quantities. The list has the environment's
   quantities by name; one with another size than the term needs is greyed
   out.
3. Set its **weight** and its settings. A number may follow a task setting,
   as any other term's.
4. Train. The RL Training Dashboard lists the term by its name, with its part
   of an episode's return, and says how much of a step the Python terms take.

See [Build a task from nodes](../../usage/rl_task_nodes.md) for the rest of
the task.

## If something goes wrong

A term that fails stops the run at once. The dashboard names the term, the
bundle and the line of `node.py`; **Python's own words** has the traceback,
and **Show the term** and **View code** go to it.

| Message | Cause |
|---|---|
| `the code in node.py changed since it was approved` | The file was edited as the run started. Read and approve it again |
| `the quantity 'body' is not picked yet` | Pick it in the term's Properties |
| `value gave a Tensor of shape [4, 3]; it must give one number per copy` | Reduce the columns: `.sum(1)`, or take one with `.slice(1, k, k + 1)` |
| `it gave nan for copy 2`, `it gave inf for copy 0` | A division by zero or a logarithm of 0. Add a small number, or bound the value with `.clip(low, high)` |
| `it gave two answers for the same step` | The term uses random numbers or remembers earlier steps |
| `the step is over: a term must not keep it for later` | The term stored `step` on `self` |

**The Python code of 'x' has changed since this policy was trained** in
Policy Playback: the policy plays, but its return is counted with the new
code.

## Limits

- The Engine calls each term once per step, for all copies together, and the
  run waits for the answer. Keep a term to tensor arithmetic.
- A term holds its place in the graph, not in a plugin's task file: saving
  the task as a file leaves the Python terms out and says so.
- The graph stores which term it uses, not its code. Give someone the bundle
  with the graph.
