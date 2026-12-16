---
title: Build a task from nodes
description: Say in the graph what a policy observes, what earns reward, what ends an episode, how it starts and how actions reach the motors.
type: how-to
area: training
audience: user
status: experimental
since: 1.0.8
owner: training
last_reviewed: 2026-12-15
related:
  - rl_training.md
  - rl_environments.md
---

Use this when a loaded plugin offers an environment that takes its task from
the graph, and you want to put the task together yourself: the model stays the
same, the task is five nodes you can read and change.

A task has five parts, one node each:

| Node | What it holds |
|---|---|
| **Observations** | What the policy observes, in order. The node's header shows how many values that is. |
| **Rewards** | The terms a step's reward is the sum of, each times its weight. A cost is a term with a negative weight. |
| **Ends** | What ends an episode. Any one term ends it. |
| **Start** | How an episode starts (noise on the start state, a keyframe, a target). Optional. |
| **Actions** | How the policy's action reaches the motors. Optional: without terms the motors get the action as it is. |

The kinds of term, their values and the models come from the plugin behind the
Environment node, so the lists you see are that plugin's. **Observations**,
**Rewards** and **Ends** also take terms you write in Python: see [Add your own terms](#add-your-own-terms).

## Before you start

- A plugin that offers such an environment is loaded (**Apps > Plugin
  Manager**). The Environment node's **Environment** list then has an
  environment that takes its task from the graph. The plugin names it; this
  page calls it the task environment.
- The canvas has a reinforcement learning graph: an Environment node, the
  layers, the heads and a learner. **View > Patterns** has ready ones under
  Reinforcement Learning.

## Steps

1. Select the **Environment** node. In **Properties**, set **Environment** to
   the task environment. A **Model** row and the **Task** and **Task
   settings** sections appear.
2. In **Model**, pick the model the task is about. **Library...** opens the
   plugin's panel where models are added.
3. From the **Nodes** panel, under **RL**, add
   **Observations**, **Rewards** and **Ends**. Add **Start** and **Actions**
   when the task needs them.
4. Wire each node's output into the Environment node's pin of the same name.
   A pin takes one node.
5. On a task node, select **+ Add a term** and pick a kind from the list.
   The term appears as a row: its name, what it is, and its value.
6. Select a row to edit that term in **Properties**: its **Name**, its
   **Kind** and the kind's values. Names of joints, bodies, sites and sensors
   are picked from the model. **Term actions** in Properties moves the term
   up or down or removes it.
7. Select the **Environment** node again and read the **Task** section. Its
   first line is the plugin's answer. When the task fits its model, the
   graph compiles and training can start. Otherwise the line names the
   term and what is wrong with it; **Show the term** selects that row.

## Numbers and task settings

A number in a term is one of three things, chosen in the list beside it:

- **Number**: a value you type.
- **Setting**: one of the task's settings, times a factor. The row shows
  what that gives now.
- **Default**: the kind's own value. A value the kind requires shows **Not
  set** until you give it one.

A task setting is a named number several terms can share, so you change it in
one place: a top speed, a reward weight, the size of the start noise. They are
listed in the Environment node's **Task settings** section, under the task's
own numbers (how many model steps one environment step takes, the episode
limit).

- **+ Add a setting** asks for a name, a value and an optional unit.
- **Remove a setting** lists the settings. One that a value still takes is
  greyed out: give that value a number or another setting first.

## Add your own terms

When the plugin has no kind for what you want to reward, show the policy or
end an episode on, write it in Python. The list that **+ Add a term** opens on
an **Observations**, **Rewards** or **Ends** node has two parts,
**From the environment's plugin** and **From Python bundles**, and
**Make a Python term...** at its end opens the form that writes one.

- A quantity a Python term measures is picked from the environment's own, by
  name. One with another size than the term needs is greyed out.
- A reward term's **weight** multiplies its answer, and can follow a task
  setting. An observation term has none: its numbers follow the plugin's own
  observation, and the Observations node keeps at least one of the plugin's
  terms.
- An ending term says which copies' episodes are over in a step. The
  environment's plugin must be able to start one copy again by itself;
  Properties says so when it cannot.
- Its code runs only after you approve it. Properties says whether it is
  approved on this PC; **Approve code...** shows the code first, and
  **View code** opens it.

[Write a reward term in Python](../sdk/guides/reward-terms.md),
[Write an observation term in Python](../sdk/guides/observation-terms.md) and
[Write an ending term in Python](../sdk/guides/ending-terms.md) have the rules
and examples.

## Keep the task as a file

When the plugin has a task file type, the **Task** section has two buttons:

- **Save as a task file...** writes the task as one of the plugin's task
  files. Saved where the plugin looks for its task files (see the plugin's
  documentation), it becomes an environment of its own, which other graphs
  and projects can pick. The file holds the plugin's own terms; Python terms
  stay in the graph.
- **Open a task file as nodes...** puts a task file's terms onto the task
  nodes wired into the Environment node, adds the nodes that are missing, and
  sets the model and the task settings. **Edit > Undo** brings back the task
  that was there.

## Train

Train as any other reinforcement learning graph: see
[Training a policy](rl_training.md). The RL Training Dashboard lists each
reward term by the name you gave it, with its part of an episode's return,
and how episodes ended, by the names of your Ends terms.

The task is part of the graph: saving the graph saves it, and a saved policy
remembers the task it was trained on. The code of a Python term is not in
either: keep its bundle with them.

## If something goes wrong

**The environment picked here has a task of its own: the task nodes wired
into it are not used**: the Environment node is set to an environment with a
fixed task. Set **Environment** to the task environment, or remove the task
nodes.

**The Task section names a term and a part the model does not have**: a term
names a joint, body, site or sensor by the name it has in the model file.
Select **Show the term** and pick the part from the list.

**The run stopped at a Python term**: the dashboard names the term and the
line of its code. **Show the term** selects it, **View code** opens the code,
and **Python's own words** has the full error.

**A task node's rows show no values**: the node feeds no Environment node, or
no model is picked yet. Wire it in and pick the **Model**.

## Related

- [Write a reward term in Python](../sdk/guides/reward-terms.md)
- [Write an observation term in Python](../sdk/guides/observation-terms.md)
- [Write an ending term in Python](../sdk/guides/ending-terms.md)
- [Training a policy](rl_training.md)
- [Environments for reinforcement learning](rl_environments.md)
- Plugin authors: `ITaskProvider` in the
  [plugin API reference](../sdk/plugin-api-reference.md)
