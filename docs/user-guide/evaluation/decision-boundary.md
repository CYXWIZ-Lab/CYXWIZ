---
title: Draw a classifier's decision boundary
description: Link a Plot node to a classic classifier's Model pin, or to a trained network's output layer, to see where its decision changes, with the test rows on top and the wrong ones ringed.
type: how-to
area: evaluation
audience: user
status: experimental
since: 1.0.8
owner: evaluation
last_reviewed: 2026-12-27
related:
  - plot-node.md
  - model-result-plots.md
  - plot-3d-and-networks.md
redirect_from: []
---

Use this when you want to see how a fitted classifier splits the space of its
features: which class it predicts where, how sure it is, and which test rows
it gets wrong.

The plot runs the fitted model on a grid over two of its features. Each cell
takes the colour of the class the model predicts there; a line marks where
the decision changes. Real rows are drawn on top, coloured by their true
class, and every wrong prediction is ringed.

## Before you start

- A classifier node fitted in the graph: **SVM Classifier**, **KNN
  Classifier**, **Logistic Regression**, **Naive Bayes**, **Decision Tree**,
  **Random Forest** or **Gradient Boosting** (with **Objective** Classes). For a network you train in the
  Engine, see [A network trained in the Engine](#a-network-trained-in-the-engine).
- Optional: a **Classic Model Predictor** whose **Model** input is linked
  from the classifier's **Model** output and whose **Data** input reads other
  rows. Those are the test rows the plot draws and counts.

The example `examples/cyxgraph/decision_boundary/decision_boundary.cyxgraph`
has both: an SVM on two moons (2 features) and an SVM on five customer
measures after a Standard Scaler. Its README says how the data was made, and
[the walk-through](../../usage/decision_boundary.md) tours it step by step.

## Steps

1. On the canvas, add a **Plot** node and link the classifier's **Model**
   output into it.
2. Double-click the Plot node. The nodes above it run in the background (the
   classifier, and the Classic Model Predictor with its Data Input), and the
   plot opens on **Decision boundary**, under **Model results** in the type
   list. A tree model (**Decision Tree**, **Random Forest**, **Gradient
   Boosting**) opens on its **Tree** instead: pick **Decision boundary** in
   the type list.
3. Read the heading: the model, its feature count and the grid; under it,
   the test rows, how many are wrong and the accuracy.
4. Optional: in the plot's toolbar, set **Shading** to **Probability**
   (strong colour where the model is sure, close to the background near a
   tie) or **Class** (every cell alike).
5. Optional: under **FEATURES**, choose the two features for **X** and **Y**.
6. Optional: with three or more features, choose what the others are held at
   under **THE OTHERS HELD AT**: **Median** (their median over the rows the
   model was fitted on) or **A row** (the values of the training row you
   type; type a value beside a feature to change it).
7. Optional: under **GRID**, type the **Points a side** (50 to 300; 200 by
   default). The model runs on every grid point.
8. Optional: under **ROWS ON TOP**, choose **Test rows** or **Training
   sample** (up to 400 of the rows the model was fitted on), and tick **Only
   the wrong rows**.
9. Hover a row for its number, its true and predicted class; hover an empty
   cell for the predicted class and how sure the model is there.

**Open the test results** opens the Classic Model Predictor's table in Data
Studio. **Open the confusion matrix** opens a Plot window with a
[confusion matrix](model-result-plots.md) of the same test rows: the
classifier's target column against the predictor's prediction column. It
follows the test rows when they are read again; nothing is added to the
canvas. **Plot with Python (copy script)** copies a matplotlib script with
the cells and the rows. **Export** saves the picture (PNG, SVG) or the rows
on top as CSV.

## A network trained in the Engine

Link the Plot node to the network's **output layer** (the layer whose output
goes into the loss) or to its **Output** node. The plot draws the trained
model: the last one trained in this session, or a checkpoint loaded with
**Train > Test > Load Checkpoint for Testing**.

1. Click **Train**. Before a model exists the plot's banner says *Not trained
   yet* and has a **Train** button.
2. Double-click the Plot node. The grid runs the model on two of its input
   columns, each point scaled by the model's own **Normalize** (the values
   measured on its training rows). The axes are the columns of the table the
   model was trained on: the Data Input's real units when no data step runs
   before training (the caption says *Real units*). When a step before
   training changes them (a scaler, an encoder, SQL), the axes are in that
   step's units: **BEFORE THE MODEL** names the steps and the caption says
   so. Before a test the dots are a sample of the training rows, and the
   banner has a **Run Test** button.
3. Click **Run Test** (or **Train > Test > Run Test**). The plot draws the
   test's rows, rings the wrong ones, and its counts are the test's: the
   same rows, the same wrong rows, the same accuracy.

The heading names the network (*network 2-16-16-2* for a stack of Dense
layers). **Open the test results** opens the test's rows in Data Studio and
**Open the confusion matrix** draws them as a confusion matrix. When the
active model changes (you train again or load another checkpoint) the plot
draws the new one. After you edit the model or its data, the banner says
*The graph changed after this model was trained* and offers **Train again**;
moving, adding or editing a Plot or Dashboard node does not count, nor
does **Unload from memory** in the Data Input.

The plot is refused, with the reason, for:

- a **middle layer**: the boundary is drawn for the network's output; the
  banner offers **Plot the output layer**. To see how a middle layer places
  the rows, link it into a **Projector**;
- an **image model** (link the layer into a Projector instead), a
  **regressor**, a model that reads **sequences** (text, tokens, audio, time
  windows), a model with **several inputs**, **metric learning**, **sparse
  rows**, or fewer than two input columns.

The example `examples/cyxgraph/decision_boundary/decision_boundary_mlp.cyxgraph`
trains a Dense 16 - ReLU - Dense 16 - ReLU - Dense 2 network on the two
moons with Normalize *From the training rows*: see
[the walk-through](../../usage/decision_boundary.md#7-the-network-graph).

## From the Model window

**Tools > Evaluation > Decision Boundary** (or **Decision boundary** in
Data Studio's **Results > Test**) opens the Model window on its **Decision
boundary** tab: the boundary of the graph's trained network without a Plot
node. It reads the canvas graph's output layer and the active model, and
draws what a Plot node on that layer draws, with the same banners, settings
and refusals; an image model or metric learning offers **Open the Projector
tab** instead. See [The Model window](../../main-window/model-window.md#decision-boundary).

To keep it in the graph, click **Put it on the canvas as a Plot node**. A
Plot node named *Plot: Decision boundary* is added reading the output
layer, with the tab's settings; it is selected and CyxWiz Studio comes
forward. **Ctrl+Z** on the canvas undoes it, and training does not read it.
If a Plot already reads the output layer (or the Output node it is linked
into), that one is selected and nothing is added; clicking again before the
new Plot shows on the canvas does not add a second one. If you edited the graph after training, it is refused: *The graph
on the canvas changed after this model was trained: train it again, then
put the plot on the canvas.*

## Read it correctly

- **Two features:** the slice is the model's exact boundary.
- **Three or more features: a slice.** Only X and Y vary; the caption says
  what the others are held at. A test row whose other features differ from
  those values can sit on the "wrong" side in the picture and still be
  predicted right. The counts in the heading always use each row's own
  values.
- **PCA map** (toolbar **View**, three or more features): the rows placed by
  the two widest directions of the scaled training rows, coloured by the
  predicted class, with each axis's share of the variance. It is a map of the
  rows, not a boundary: the space between rows is not predicted.
- **No test rows yet:** the dots are a sample of the training rows, and a
  line above the plot says so.
- **Large results kept on disk** are read as an even sample of up to
  500,000 rows. The line under the heading then says "sample of" and the
  full count, the accuracy is over the sample, and **MODEL** says how many
  rows the model was fitted on and how many were read.
- **Steps that fit before the model** (a scaler on the training rows, its
  *Transform Only* copy on the test rows): the side panel names them under
  **BEFORE THE MODEL**. When every one only shifts and scales its columns
  (**Standard**, **MinMax**, **Max-Abs** or **Robust Scaler**, or **Missing
  Value**, which leaves complete rows as they are), the grid is in real
  units: each grid point goes through the steps with their saved values,
  then the model, and the rows are drawn as they were before the steps.
  After a step that cannot be undone exactly (such as **PCA** or **Quantile
  Transform**), or another step between them and the model, the axes show
  the values the model sees, labelled *scaled*, and the caption says so.
  The test rows are drawn in real units only when the Classic Model
  Predictor reads them straight from *Transform Only* copies of the same
  steps (each copy's **State** linked from its step); with anything else in
  between, such as a **Select Columns** after the copy, the axes are scaled
  too.

The defaults for a new plot (grid points a side, shading, rows on top and
only the wrong rows, the view, what the others are held at) are in
**Preferences > Studio > Plot node decision boundary**; each node's window
keeps its own in `plot_spec`, and Properties marks a value left to the
default with *(default)*.

## If something goes wrong

| Message | What to do |
| --- | --- |
| A decision boundary needs a fitted classifier | Link the Plot to a classifier's **Model** output, not its **Predictions**. |
| ... predicts numbers, not classes | An **SVM Regressor**, or **Gradient Boosting** with **Objective** Numbers or Time to event, has no classes to draw. |
| Decision boundary not available for this model | The reason follows. Images: two pixels say nothing about how a model tells images apart; link a layer into a **Projector**. A network that is a regressor, reads sequences, has several inputs, learns a metric or reads sparse rows has no grid of two columns to draw. |
| No test rows: link the Model output into a Classic Model Predictor | Add one with its **Data** input on other rows, then **Refresh**. |
| Not trained yet | A network: click **Train** in the banner (or the canvas toolbar). |
| ... is a middle layer | A network: click **Plot the output layer**, or link the layer into a Projector. |
| No test rows yet ... Run Test | A network: click **Run Test** in the banner. |
| The graph changed after this model was trained | Click **Train again**, or undo the edit. |
| The graph on the canvas changed after this model was trained: train it again, then put the plot on the canvas | The Model window's **Put it on the canvas**: train the graph as it is now, then click it again. |
| ... is running on the model: the boundary is drawn when it has finished | Train, a test or another job (Explain, Feature Importance, the same boundary in another window) has the model; the plot asks again every second and draws by itself when it ends. |
| The rows the model was trained on ... are not loaded | Open its Data Input and **Apply**, then **Refresh**. |
| **Shading** shows **Class** after you chose **Probability** | The model gives classes only: an SVM fitted without **Probability columns**, or a tree model. The caption and the **Shading** tooltip say which; refit the SVM with **Probability columns** on to shade by how sure it is. |

The classic classifiers fit on every row they get, except the tree models:
after a Data Split a **Decision Tree**, **Random Forest** or **Gradient
Boosting** fits on the Train rows only (see
[Steps learn from the Train rows](../../concepts/steps-learn-from-train-rows.md)).
The plot does not tell those rows apart yet: for a tree model after a Data
Split, **Median** and **Training sample** read every row of its table, the
Validation and Test rows too. To keep the test rows out of the fit, give the
classifier and the Classic Model Predictor separate inputs, as the example
does.

## Related

- [Plot data on the canvas](plot-node.md)
- [The Model window](../../main-window/model-window.md#decision-boundary)
- [Plots of model results](model-result-plots.md)
- [The splits of a trained tree model](plot-3d-and-networks.md)
