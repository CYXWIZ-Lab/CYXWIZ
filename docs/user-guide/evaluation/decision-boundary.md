---
title: Draw a classifier's decision boundary
description: Link a Plot node to a classic classifier's Model pin to see where its decision changes, with the test rows on top and the wrong ones ringed.
type: how-to
area: evaluation
audience: user
status: experimental
since: 1.0.8
owner: evaluation
last_reviewed: 2026-12-11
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
  **Random Forest** or **Gradient Boosting**.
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
| ... predicts numbers, not classes | An **SVM Regressor** has no classes to draw. |
| Decision boundary not available for this model | The model reads images. Two pixels say nothing about how it tells images apart. |
| No test rows: link the Model output into a Classic Model Predictor | Add one with its **Data** input on other rows, then **Refresh**. |
| **Shading** shows **Class** after you chose **Probability** | The model gives classes only: an SVM fitted without **Probability columns**, or a tree model. The caption and the **Shading** tooltip say which; refit the SVM with **Probability columns** on to shade by how sure it is. |

The classic classifiers fit on every row they get. To keep the test rows out
of the fit, give the classifier and the Classic Model Predictor separate
inputs, as the example does.

## Related

- [Plot data on the canvas](plot-node.md)
- [Plots of model results](model-result-plots.md)
- [The splits of a trained tree model](plot-3d-and-networks.md)
