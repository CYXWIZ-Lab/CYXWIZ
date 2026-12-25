---
title: Fold nodes into subgraphs and Preparation Recipes
description: Collapse a selection of nodes into one Subgraph node, expand it again, and make it a Preparation Recipe that runs as one stage.
type: how-to
area: graph-editor
audience: user
status: experimental
since: 1.0.7
owner: graph-editor
last_reviewed: 2026-11-27
related:
  - canvas.md
  - groups-frames-and-names.md
  - ../../reference/nodes/workflow/subgraph.md
  - ../data-studio/prepare.md
redirect_from: []
---

A **subgraph** folds two or more nodes into one **Subgraph** node, to keep a
large graph readable. A subgraph has one of two roles:

- **Visual group** (the role a new subgraph gets): it only tidies the
  canvas. Collapsed, its nodes do not run; expand it, or make it a
  Preparation Recipe, to run them.
- **Preparation Recipe**: one runnable data-preparation stage. One dataset
  goes in, the steps run in order, and one prepared dataset comes out, with
  the same result as running the steps as separate nodes. Data Studio's
  [Prepare job](../data-studio/prepare.md) edits a graph's recipe.

For groups that only draw a box around nodes, see
[Organise a graph](groups-frames-and-names.md).

## Create a subgraph

1. On the canvas, select two or more nodes (Ctrl+click, or drag a box).
2. Right-click empty canvas and choose **Actions > Create Subgraph**, or
   press **Ctrl+Shift+U**.

The selected nodes are replaced by one node named **Subgraph**, placed where
they were and selected. Links from outside the selection to inside it become
the subgraph's input pins; links from inside to outside become its output
pins. **Ctrl+Z** undoes it.

A node that is already a subgraph, or inside one, cannot go into another:
subgraphs do not nest. **Create Subgraph** is greyed with fewer than two
nodes selected.

## Expand and collapse

To see or edit the nodes inside:

1. Select the Subgraph node.
2. Right-click empty canvas and choose **Actions > Expand Subgraph**, or
   press **Expand** in **Properties**.

The nodes come back onto the canvas inside a frame, at the places they had;
nodes in the way move aside to make room. A link cannot cross the frame's
border while the subgraph is expanded; collapse it first.

To fold the nodes again, select the subgraph and choose **Actions >
Collapse Subgraph**, or press **Collapse** in **Properties**. The nodes that
moved aside go back, unless you moved them since. Expanding and collapsing
are undo steps.

While the graph trains, tests or runs a pipeline, the canvas is locked and
subgraphs cannot be created, expanded or collapsed.

## Make it a Preparation Recipe

1. Select the Subgraph node.
2. Right-click empty canvas and choose **Actions > Make Preparation
   Recipe**, or press **Make Preparation Recipe** in **Properties**.

The Engine checks the subgraph first. A recipe:

- has exactly one output, a dataset;
- has 1 to 8 dataset inputs;
- holds only row and column operations, text cleaning, group-by, joins,
  SQL steps and checks. Sources, exports, splits, fitted transforms,
  tokenizers and models stay outside it;
- has exactly one connection to each step input, from another step or a
  recipe input. Every step must lead to the output without forming a loop.

If the subgraph does not qualify, a window titled **Pipeline** says *This
subgraph cannot be a Preparation Recipe.* and why, for example *step ...
does not lead to the recipe output; remove it or connect it*. Nothing
changes. Fix the steps (expand the subgraph to reach them) and try again.

To turn a recipe back into a visual group, choose **Actions > Make Visual
Group** or press **Make visual group** in **Properties**. Its steps no
longer run while it is collapsed.

## The Subgraph in Properties

Select a Subgraph node to see, in **Properties**:

- its name and its role, **Preparation Recipe** or **Visual group**, with a
  line on what that role does;
- **Expand** or **Collapse**, and **Make Preparation Recipe** or **Make
  visual group**;
- **Steps, in run order** (a recipe) or **Nodes** (a visual group): one
  row per node with its type and its last run result (*n rows*, *passed*
  or *failed*). Click a row to show that node on the canvas; a collapsed
  subgraph expands first;
- **Details**: a **Name** field, then the node id, type, role, the recipe
  contract, whether it is expanded, its pins (*n in, m out*), the ids of
  its steps and its stored parameters. The role is set with the buttons,
  never typed.

## Related

- [Subgraph node reference](../../reference/nodes/workflow/subgraph.md)
- [Prepare data in Data Studio](../data-studio/prepare.md)
- [Move around the canvas](canvas.md)
