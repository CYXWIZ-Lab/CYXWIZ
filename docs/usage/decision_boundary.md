# Decision boundary: a walk-through of the example

A hands-on tour of the **Decision boundary** plot with the example graph
`examples/cyxgraph/decision_boundary/decision_boundary.cyxgraph`, and of a
network trained in the Engine with `decision_boundary_mlp.cyxgraph`
([section 7](#7-the-network-graph)) and in the Model window
([section 8](#8-the-model-window)). For every
setting and message, see
[Draw a classifier's decision boundary](../user-guide/evaluation/decision-boundary.md).

The plot runs a fitted classifier on a grid over two of its features. Each
cell takes the colour of the class the model predicts there, a line marks
where the decision changes, and real rows sit on top in the colour of their
true class, with every wrong prediction ringed.

## The example graph

```
Moons, training rows -> SVM Classifier -+-> Moons boundary (Plot)
                                        +-> SVM on the test rows <- Moons, test rows
Segments, training rows -> Standard Scaler -> SVM Classifier (segments) -+-> Segments boundary (Plot)
                                  | State                                +-> SVM on the test rows (segments)
Segments, test rows -> Standard Scaler (test rows) ----------------------------^
```

Each classifier is fitted on its training rows. A **Classic Model Predictor**
linked from the same **Model** output runs it on rows it never saw: those are
the test rows the plot draws and counts. The data ships beside the graph
(made-up, no download); `make_data.py` in the folder writes it again and
prints the figures below. See the folder's
[README](../../examples/cyxgraph/decision_boundary/README.md).

## 1. Open the graph

1. **File > Open** and choose
   `examples/cyxgraph/decision_boundary/decision_boundary.cyxgraph`.
2. Double-click **Moons boundary**. The nodes above it run in the
   background (the SVM, the predictor and their Data Inputs) and the Plot
   window opens on **Decision boundary**, under **Model results**.

## 2. Read the moons plot

- **The heading:** *Decision boundary · SVM (rbf kernel) · 2 features ·
  grid 200 × 200*: the model, how many features it reads and the grid it
  was run on.
- **Under it:** *80 test rows · 3 wrong · accuracy 96.2%*. scikit-learn
  gives the same on these files.
- **The colours:** the cells take the class the SVM predicts there; the dots
  take their true class. A dot in a cell of the other colour is a wrong
  prediction, and it is ringed: three here, where the two moons overlap.
- **The line:** where the decision changes from one class to the other.
- **Hover** a dot for its row, its true and predicted class; hover an empty
  cell for the predicted class and how sure the model is there.

With two features the picture is the model's exact boundary.

## 3. Try the settings

- **Shading** (toolbar): **Probability**, the default, draws strong colour
  where the model is sure and fades near the line where it is not;
  **Class** draws every cell alike. The SVM has probabilities because its
  **Probability columns** setting is on; without it the plot shades by
  class.
- **Only the wrong rows** (side panel, ROWS ON TOP): the three ringed rows
  alone.
- **Rows on top > Training sample**: the 320 rows the SVM was fitted on
  instead of the test rows.
- **Open the test results** opens the predictor's table in Data Studio;
  **Open the confusion matrix** opens a Plot window with the test rows'
  true class against the prediction (77 right, 3 wrong).

## 4. Five features: a slice

Double-click **Segments boundary**: an SVM (RBF) fitted on five customer
measures (`visits`, `basket_size`, `returns`, `age`, `spend`) to tell five
segments apart, after a **Standard Scaler**.

- **Under the heading:** *62 test rows · 0 wrong · accuracy 100.0%*.
- **Why a scaler:** on the raw columns the same SVM gets 15 of the 62 test
  rows wrong (75.8%): `spend` runs from about 8 to over 1,900 and outweighs
  the other measures in the kernel. The **Standard Scaler** fits each
  column's mean and scale on the 186 training rows. Its copy on the test
  rows, **Standard Scaler (test rows)**, is in *Transform Only* and takes
  those values over the **State** link: the test rows never set the scale.
  See [Fit on the training rows, apply to the test rows](../user-guide/graph-editor/fit-on-training-apply-to-test.md).
- **BEFORE THE MODEL** (side panel): *Standard Scaler, fitted on the
  training rows*. The grid is in real units: each grid point goes through
  the scaler, then the model, so the axes read real `visits` and
  `basket_size`.
- **The slice:** only X (`visits`) and Y (`basket_size`) vary. The caption
  says the others are held at their training median: `returns` 4.476,
  `age` 47.77, `spend` 50.41.
- **Why rows can sit in a colour not their own:** each row has its own
  `returns`, `age` and `spend`; the heading's counts use them, the picture
  does not. A slice shows the model at one setting of the other features,
  not every row's own decision.
- **Other features:** set **X** and **Y** to two other measures.
- **THE OTHERS HELD AT > A row:** type a training row's number; the other
  features take that row's values, and a value beside a feature can be
  typed to see how the boundary moves.

## 5. The PCA map

With three or more features, **View > PCA map** (toolbar) places the rows by
the two widest directions of the scaled training rows instead: PC1 keeps
50.7% of the variance and PC2 23.7%. The dots are coloured by the predicted
class. It is a map of the rows, not a boundary: the space between them is not
predicted.

## 6. Export and keep your defaults

- **Export** (plot toolbar): the picture as PNG or SVG, or the rows on top
  as CSV (row, the two features, true and predicted class, wrong).
  **Plot with Python (copy script)** copies a matplotlib script with the
  cells and the rows.
- **Preferences > Studio > Plot node decision boundary:** the grid points a
  side (50 to 300, 200 by default), the shading and the rows on top a new
  plot starts with. Each Plot node keeps its own in its `plot_spec`.

## 7. The network graph

`decision_boundary_mlp.cyxgraph` in the same folder trains a network in the
Engine on the same moons files:

```
Moons, training rows -> Data Split (Training) -> Data Loader -> Normalize -> Dense 16 -> ReLU
Moons, test rows ----> Data Split (Test)          | labels     -> Dense 16 (second) -> ReLU (second)
                                                  |            -> Output layer (Dense 2) -+-> Cross Entropy -> Adam
                                                  +-----------------------------------------^ |
                                                                                             +-> Network boundary (Plot)
```

- **Normalize** measures its mean and scale on the 280 training rows (the
  Data Split keeps 40 for validation; the 80 test rows come in on its **Test
  Dataset** input). The seeds are fixed (7), so every run trains the same
  network.
- **Before Train**, double-click **Network boundary**: the banner says *Not
  trained yet* and has a **Train** button.
- **After Train**: the heading reads *Decision boundary · network 2-16-16-2
  · 2 features · grid 200 × 200*, the dots are a sample of the training rows, and the banner
  offers **Run Test**. No data step runs before training (the Data Split
  only marks the rows' parts), so the axes read the Data Input's real `x1`
  and `x2` and the caption says *Real units*; each grid point goes through
  the model's own Normalize. A scaler between the Data Input and the Data
  Loader would put the axes in its units: **BEFORE THE MODEL** would name it.
- **After Run Test**: *80 test rows · 4 wrong · accuracy 95.0%*, the
  test's own figures. scikit-learn's `MLPClassifier` of the same shape
  (`make_data.py` prints it) gets 2 wrong (97.5%); the weights differ, so the
  counts can differ by a row or two.
- **Move the Plot or add another one**: the model still matches the graph.
  **Change a Dense layer's units**: the banner says the graph changed and
  offers **Train again**.
- **Link the Plot to Dense 16 instead**: it is refused, *Dense 16 is a middle
  layer*, with **Plot the output layer**; a **Projector** shows how a middle
  layer places the rows.

## 8. The Model window

With `decision_boundary_mlp.cyxgraph` trained and tested:

- **Tools > Evaluation > Decision Boundary** opens the Model window on
  **Decision boundary**: the same map as **Network boundary**, *80 test
  rows · 4 wrong · accuracy 95.0%*, with its own view, shading and grid on
  the right. **Decision boundary** under Data Studio's **Results > Test**
  opens the same tab.
- Delete the **Network boundary** Plot node, then click **Put it on the
  canvas as a Plot node**: *Plot: Decision boundary* is added below
  **Output layer** (the Dense 2 the loss reads), selected, with the tab's
  settings.
  **Ctrl+Z** on the canvas takes it away again.
- Click it again while a Plot reads the output layer: that Plot is selected
  and nothing is added.
- Change a Dense layer's units: the banner says the graph changed, and
  **Put it on the canvas** is refused until you train again.
