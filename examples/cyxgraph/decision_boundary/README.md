# Decision boundary (Plot node on a classifier's Model output)

**Graph:** `decision_boundary.cyxgraph`. **Walk-through:** [Decision boundary: a walk-through of the example](../../../docs/usage/decision_boundary.md). **Reference:** [Draw a classifier's decision boundary](../../../docs/user-guide/evaluation/decision-boundary.md).

Two classifiers, each fitted on training rows and run on separate test rows
by a Classic Model Predictor. A Plot node on each classifier's **Model**
output draws its decision boundary with the test rows on top.

```
Moons, training rows -> SVM Classifier -+-> Moons boundary (Plot)
                                        +-> SVM on the test rows <- Moons, test rows
Segments, training rows -> Naive Bayes -+-> Segments boundary (Plot)
                                        +-> Naive Bayes on the test rows <- Segments, test rows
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
| Segments boundary | Decision boundary · Naive Bayes (Gaussian) · 5 features · grid 200 × 200 | 62 test rows · 0 wrong · accuracy 100.0% |

On the segments plot the caption says that `returns` 4.476, `age` 47.77 and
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

The segments half will move to a Standard Scaler and an SVM (RBF), the
scale fitted on the training rows and applied to the test rows, once the
graph can carry a fitted scale from one branch to the other. On these raw
columns an SVM gets 15 of the 62 test rows wrong (`spend` outweighs the
other measures), so Naive Bayes stands in until then.

The SVM is fitted with **Probability columns** on; without them it gives
classes only and the plot shades by class. Both classifiers fit on every
row they get, so the test rows reach them only through the Classic Model
Predictor.
