---
title: Fit on the training rows, apply to the test rows
description: Link a scaler's State output to a Transform Only copy on the test rows, so the test rows get the training rows' mean and scale.
type: how-to
area: graph-editor
audience: user
status: experimental
since: 1.0.8
owner: graph-editor
last_reviewed: 2026-12-10
related:
  - connect-nodes.md
  - node-properties.md
  - ../../concepts/steps-learn-from-train-rows.md
  - ../evaluation/decision-boundary.md
redirect_from: []
---

When your training rows and test rows come in on two Data Inputs, a step
that learns from the data (a scaler, Missing Value, PCA, a vectorizer) must
fit on the training rows only and apply those values to the test rows. Do it
with a **State** link from the fitting step to a copy of it.

The example `examples/cyxgraph/decision_boundary/decision_boundary.cyxgraph`
does this for customer measures before an SVM.

## Link the fitted values

1. On the training branch, add the step (for example **Standard Scaler**)
   between the Data Input and the model. Leave **Mode** at
   *Fit + Transform*. Its **State** output appears beside its rows output.
2. On the test branch, add a second **Standard Scaler** after the test Data
   Input. In **Properties**, set **Mode** to *Transform Only*. The node gets
   a **State** input.
3. Drag from the first scaler's **State** output to the second scaler's
   **State** input.
4. Link the second scaler's rows output to the node that reads the test
   rows, such as a **Classic Model Predictor**.

Run the graph (**Execute Pipeline**, or a Plot node above it). The first
scaler fits on the training rows and saves its values in the project; the
second runs after it and applies them. It never fits.

## Check where the values come from

Select a step in **Properties > Fitted state**:

| Step | Shows |
| --- | --- |
| The fitting step | **Fitted on** (rows and columns), **Saved** (in the project, at each run), **Used by** (each copy that takes its State; select a name to show it on the canvas) |
| A copy with a State link | **From** (the fitting step), **Fitted on**, **Columns** |
| A copy without a link | **State file**, and **Not ready** while there is no file |

**Fitted on** reads *not run yet* until the first run.

## Use values saved elsewhere

A *Transform Only* step without a State link reads a `.cyxstate.json`
file: one saved by another project, or by an earlier run (the project's
`artifacts/preprocessing` folder). Pick it in **State file**. When you link
a State, the file field hides: the link wins.

## When a link is refused

| Message | What to do |
| --- | --- |
| State takes the fitted values of a Standard Scaler, not rows. … | Link the State output of the step that fits, not a rows output. |
| State takes the fitted values of a Missing Value; this State holds a Standard Scaler's … | Link a State from a step of the same kind. |
| The State output carries fitted values, not rows … | Link the State output to a State input, not to a rows input. |
| Not ready: Transform Only needs fitted values. Link a State, or pick a state file. | Link a State, or pick a state file. |

A graph file that already holds a refused link fails at **Compile** with
the same words.

## Related

- [Connect nodes](connect-nodes.md)
- [Steps learn from the Train rows](../../concepts/steps-learn-from-train-rows.md)
- [Draw a classifier's decision boundary](../evaluation/decision-boundary.md)
