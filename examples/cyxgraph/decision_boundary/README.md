# Decision boundary (Plot node on a classifier's Model output)

**Graphs:** `decision_boundary.cyxgraph` (classic classifiers) and `decision_boundary_mlp.cyxgraph` (a network trained in the Engine, [below](#a-network-trained-in-the-engine)). **Walk-through:** [Decision boundary: a walk-through of the example](../../../docs/usage/decision_boundary.md). **Reference:** [Draw a classifier's decision boundary](../../../docs/user-guide/evaluation/decision-boundary.md).

Two classifiers, each fitted on training rows and run on separate test rows
by a Classic Model Predictor. A Plot node on each classifier's **Model**
output draws its decision boundary with the test rows on top. The segments
model reads its measures through a Standard Scaler fitted on the training
rows; a Transform Only copy on the test rows takes the scaler's mean and
scale over the **State** link.

```
Moons, training rows -> SVM Classifier -+-> Moons boundary (Plot)
                                        +-> SVM on the test rows <- Moons, test rows
Segments, training rows -> Standard Scaler -> SVM Classifier (segments) -+-> Segments boundary (Plot)
                                  | State                                +-> SVM on the test rows (segments)
Segments, test rows -> Standard Scaler (test rows) ----------------------------^
```

## The data

Made up, no download needed. `make_data.py` writes the four files and
prints the figures below (it needs numpy, pandas and scikit-learn):

```bash
python examples/cyxgraph/decision_boundary/make_data.py
```

- `moons_train.csv` (320 rows) and `moons_test.csv` (80 rows): scikit-learn's
  two moons, 400 points with noise 0.27 (`random_state` 7), columns `x1`,
  `x2` and `label` (0 or 1), split 80 / 20 by class (`random_state` 1).
- `segments_train.csv` (186 rows) and `segments_test.csv` (62 rows): the rows
  of `../analysis/customer_segments.csv` (five measures `visits`,
  `basket_size`, `returns`, `age`, `spend` and the `segment`: delta, east,
  north, outlier, ridge), split 75 / 25 by segment (`random_state` 3).

## Run it

1. Open the graph (File > Open, or `cyxwiz-engine <project> examples/cyxgraph/decision_boundary/decision_boundary.cyxgraph`).
2. Double-click **Moons boundary**. The nodes above it run in the
   background and the plot opens on **Decision boundary**.
3. Double-click **Segments boundary** for the five-feature model.

Expected result (scikit-learn gives the same counts on these files):

| Plot | Heading | Under it |
| --- | --- | --- |
| Moons boundary | Decision boundary · SVM (rbf kernel) · 2 features · grid 200 × 200 | 80 test rows · 3 wrong · accuracy 96.2% |
| Segments boundary | Decision boundary · SVM (rbf kernel) · 5 features · grid 200 × 200 | 62 test rows · 0 wrong · accuracy 100.0% |

On the segments plot the side panel says **BEFORE THE MODEL**: *Standard
Scaler, fitted on the training rows*. The grid is in real units: each grid
point goes through the scaler, then the SVM, so the axes read real `visits`
and `basket_size`. The caption says that `returns` 4.476, `age` 47.77 and
`spend` 50.41 are held at their training median (the medians of the 186
training rows). **View > PCA map** places the rows by the two widest
directions of the scaled training rows: PC1 keeps 50.7% of the variance and
PC2 23.7%.

Things to try:

- **Shading**: **Probability** (the default) fades the colour near the
  moons' boundary where the SVM is unsure; **Class** draws every cell alike.
- **Only the wrong rows**: the three ringed moons rows alone.
- **Rows on top > Training sample**: the 320 training rows instead.
- On the segments plot, **X** `age` and **Y** `spend`, then **The others
  held at > A row** and a training row number.

Why the scaler: on the raw columns the same SVM gets 15 of the 62 test rows
wrong (`spend` outweighs the other measures). Select **Standard Scaler
(test rows)** and read **Properties > Fitted state**: **From** names the
scaler on the training rows, fitted on 186 rows and 5 columns.

The SVMs are fitted with **Probability columns** on; without them they give
classes only and the plot shades by class. Both classifiers fit on every
row they get, so the test rows reach them only through the Classic Model
Predictor.

## A network trained in the Engine

**Graph:** `decision_boundary_mlp.cyxgraph`. A network on the same moons
files: Normalize *From the training rows*, Dense 16 - ReLU - Dense 16 - ReLU
- Dense 2, Cross Entropy, Adam (learning rate 0.01), 60 epochs, batch 32,
seeds 7. The Data Split keeps 280 of the 320 training rows for training and
40 for validation; the 80 test rows come in on its **Test Dataset** input. A
Plot node on the output layer (**Output layer**, the Dense 2 linked into the
loss) draws the trained network's boundary.

1. Open the graph and click **Train**. Before that the plot's banner says
   *Not trained yet* and has a **Train** button.
2. Double-click **Network boundary**: the dots are a sample of the training
   rows, and the banner offers **Run Test**.
3. Click **Run Test**: the plot draws the 80 test rows with the test's own
   figures.

Expected result (the seeds are fixed; a test pins the Engine's figure):

| Plot | Heading | Under it |
| --- | --- | --- |
| Network boundary | Decision boundary · network 2-16-16-2 · 2 features · grid 200 × 200 | 80 test rows · 4 wrong · accuracy 95.0% |

`make_data.py` prints scikit-learn's `MLPClassifier` of the same shape,
scaling and optimiser as a reference: 80 test rows, 2 wrong (97.5%). It has
other weights and fits on all 320 training rows, so its count can differ
from the Engine's by a row or two.

Things to try: move the Plot or add another one (the model still matches the
graph); change a Dense layer's units (the banner says the graph changed and
offers **Train again**); link the Plot to **Dense 16** (refused: a middle
layer, with **Plot the output layer**).
