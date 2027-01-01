---
title: Connect nodes
description: Link nodes pin to pin, learn which pins connect, remove links, and find out why a link was refused.
type: how-to
area: graph-editor
audience: user
status: stable
since: 1.0.7
owner: graph-editor
last_reviewed: 2026-12-31
related:
  - canvas.md
  - find-and-add-nodes.md
  - compile-and-run.md
---

Use this to wire nodes into a graph: data flows from an output pin on the
right side of a node to an input pin on the left side of the next.

## Make a link

1. Point at the small circle on the right edge of a node (an output pin).
2. Drag to a circle on the left edge of another node (an input pin) and
   release.

You can also drag from an input to an output; the link is the same. If the
link appears, it is made. If it snaps back, it was refused; see
[When a link is refused](#when-a-link-is-refused).

The **Multiclass image classification** example graph is linked like
this (the Data Loader's second output carries the labels to the loss):

```mermaid
flowchart LR
    A[Data Input] --> B[Data Split]
    B --> C[DataLoader]
    C --> N[Normalize]
    N --> D1[Dense] --> R1[ReLU] --> D2[Dense] --> R2[ReLU] --> D3[Dense]
    D3 --> L[CrossEntropy]
    C -- labels --> L
    L --> O[Adam]
    O --> X[Output]
```

Open it from an empty canvas (**Open an example graph**) to see the exact
pins of a working graph.

## Read a pin

Hover a pin. The tooltip shows the node, whether it is an **Input** or
**Output**, **Pin:** (its name), **Type:** (what it carries),
**Connections:** (how many links, or **Not connected**) and what the pin is
for.

### Pin types

| Type | Carries |
| --- | --- |
| **Tensor** | Numbers flowing through the model or a data step. |
| **Labels** | The targets the model learns. |
| **Parameters** | Model parameters. |
| **Loss** | A loss value. |
| **Optimizer** | An optimizer. |
| **Dataset** | A dataset. |
| **Environment** | Simulation environment copies, for reinforcement learning. |
| **State** | The values a step fitted on its rows (a scaler's mean and scale), from a step in *Fit + Transform* to a copy in *Transform Only*. |

## Which pins connect

- An output connects to an input. Two outputs or two inputs never connect.
- The types must be the same, unless one side is **Tensor**: a Tensor pin
  connects to any type. So Labels to Loss is refused, but Tensor to Labels
  is allowed.
- A normal input takes **one** link. The **Input 3+** pin of merge nodes
  such as Concatenate and Add takes any number.
- An SQL step has a **free pin** under its last input, a dashed circle in the
  accent colour, while it has fewer than 8 inputs. Drop a link on it to add an
  input with that link; **Ctrl+Z** takes both back. You name and remove inputs
  in Properties; see
  [Add another input](../data-studio/sql-workbench.md#add-another-input).
- A **State** pin takes only a State from a step of the same kind: a
  Standard Scaler's State goes to a Standard Scaler in *Transform Only*. A
  Tensor pin does not stand in for it. See
  [Fit on the training rows, apply to the test rows](fit-on-training-apply-to-test.md).
- A node cannot link to itself, and the same link cannot be made twice.
- A link cannot cross the border of an expanded subgraph. Collapse it first.

The canvas does not check for loops when you link. **Compile** reports
them.

The canvas lets you link **Labels** into a Tensor input, but **Compile**
accepts Labels only on their way to a loss's targets or a metric, through
data and preprocessing steps such as One Hot Encode. Labels wired into a
layer, an activation or a merge of the model are refused, naming that node:
a model that reads its labels learns to copy them.

### Pin colours

On the canvas a pin's colour shows the node's state, not its type:

| Pin | Means |
| --- | --- |
| Hollow, neutral colour | Not compiled yet. |
| Filled, warning colour | The node failed to compile. |
| Hollow, green | Compiled. |
| Filled, green | Trained, or running now. |
| Filled, red | The node failed during a run. |
| Dashed, accent colour | A free pin: not an input yet. Drop a link on it to add one. |

To see what a pin carries, hover it, or select the node and read the
**Inputs** and **Outputs** in the **Info** panel, where each type has its
own colour.

### Link colours

A data link's colour follows the last compile and run, like the pins:

| Link | Means |
| --- | --- |
| Faint neutral colour | Not compiled yet. |
| Caution colour (orange in the default theme) | The node at either end failed to compile. |
| Faint green | Compiled. |
| Solid green | Trained. |
| Pulsing between the warning and success colours | Training is running. |
| Pulsing in the running colour, then green | **Execute Pipeline** is passing data along it, then has passed it. |

Links you draw are always data links. A graph file can mark a link as
another kind; such a link keeps its kind's colour, taken from the theme's
chart colours in this order: attention (1), dense skip (2), residual
skip (3), parameter (4), gradient (5), loss (6). The kind changes only the
colour, not what the link carries.

Hover a link next to a node that will not compile to read
**&lt;node&gt;: will not compile** and the compiler's message.

## When a link is refused

A link that breaks a **State** rule snaps back, and the canvas says why
while you drag over the pin ("**Cannot link**") and for a few seconds after
you let go, for example: "State takes the fitted values of a Standard
Scaler, not rows. Link the State output of the Standard Scaler that fits on
the training rows."

A link that a **free pin** cannot take also says why, for any rule it
breaks: while you drag over the pin ("**Cannot link**") and for a few seconds
after you let go (a link from the step's own output only while you drag). No
input is added. When the link can go there, the pin says "Drop a link here to
add an input" instead.

When a link breaks another rule, it snaps back. The canvas shows no
message. The reason is written only to the log:

1. Open the **Console** and its **Logs** tab.
2. Type `Link validation failed` in **Search messages**.
3. Read the reason at the end of the newest line:

| Reason | What to do |
| --- | --- |
| `Incompatible pin types` | Link to a pin of the same type, or to a Tensor pin. |
| `Target pin has reached maximum connections` | The input already has its one link. Remove that link first. |
| `Connection already exists` | Nothing to do; the link is there. |
| `Cannot connect node to itself` | Link to another node. |
| `Source must be an output pin` / `Target must be an input pin` | Drag between an output and an input. |
| `Collapse the subgraph before changing external connections.` | Collapse the subgraph, then link. |

### Linking a convolution to a flat layer

When you link the output of a convolution or pooling layer to a layer
that takes a flat input (such as Dense), the Engine asks
**&lt;layer&gt; needs a flat input** and offers **Insert Flatten**. Click it to
add a Flatten node between the two with both links; **Cancel** adds
nothing. **Ctrl+Z** removes the Flatten again. After a **Conv1D** or a 1-D
pool the message also names the other choices: a **Global Avg Pool** or
**Global Max Pool** for rows of different lengths, **Time Distributed** for a
Dense on every step. A node with a shape problem
shows a warning triangle; hover it for the suggestion.

## Remove a link

There is no right-click menu on a link, and the **Delete** key removes
nodes, not links.

1. Hold **Ctrl**.
2. Drag the end of the link at the input pin away from the pin.
3. Release it on an empty part of the canvas. The link is removed.

**Ctrl+Z** brings it back. Deleting a node also removes its links.

To replace the link into an input, remove the old link first, then make the
new one.

## Related

- [Move around the canvas](canvas.md)
- [Compile and run a graph](compile-and-run.md)
