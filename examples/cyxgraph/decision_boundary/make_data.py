"""Makes the decision boundary example's data (TOFIX134 decision boundary, slice S1).

moons_train.csv / moons_test.csv: scikit-learn's two moons, 400 rows (noise 0.27,
random_state 7), x1, x2 rounded to 4 places, label 0 or 1; split 320 / 80
(test_size 0.2, random_state 1, stratified).

segments_train.csv / segments_test.csv: the rows of ../analysis/customer_segments.csv
(5 measures, 5 segments), split 186 / 62 (test_size 0.25, random_state 3,
stratified).

Run from anywhere: python make_data.py. Needs numpy, pandas, scikit-learn. It
prints the figures the Engine's Plot node shows for the graph's models (the
scikit-learn models the Engine's nodes follow), from the files as written.

decision_boundary_mlp.cyxgraph (slice S2) trains a network in the Engine:
Normalize from the training rows, Dense 16 - ReLU - Dense 16 - ReLU - Dense 2,
cross-entropy, Adam 0.01, 60 epochs, seed 7, 280 training rows (the Data Split
keeps 40 for validation). The last lines print scikit-learn's MLPClassifier
on the same rows as a reference: a network of the same shape, not the same
weights, so its count can differ from the Engine's by a few rows.
"""
import os

import numpy as np
import pandas as pd
from sklearn.datasets import make_moons
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

here = os.path.dirname(os.path.abspath(__file__))

X, y = make_moons(n_samples=400, noise=0.27, random_state=7)
X = np.round(X, 4)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=1, stratify=y)
for name, xs, ys in (("moons_train.csv", Xtr, ytr), ("moons_test.csv", Xte, yte)):
    pd.DataFrame({"x1": xs[:, 0], "x2": xs[:, 1], "label": ys}).to_csv(os.path.join(here, name), index=False)

d = pd.read_csv(os.path.join(here, "..", "analysis", "customer_segments.csv"))
train, test = train_test_split(d, test_size=0.25, random_state=3, stratify=d["segment"])
train.to_csv(os.path.join(here, "segments_train.csv"), index=False)
test.to_csv(os.path.join(here, "segments_test.csv"), index=False)

# What the graph's models give on these files.
tr = pd.read_csv(os.path.join(here, "moons_train.csv"))
te = pd.read_csv(os.path.join(here, "moons_test.csv"))
svm = SVC(C=3.0, probability=True, random_state=0).fit(tr[["x1", "x2"]], tr["label"])
wrong = int((svm.predict(te[["x1", "x2"]]) != te["label"]).sum())
print(f"moons, SVM Classifier (C 3, rbf): {len(te)} test rows, {wrong} wrong, accuracy {100 * (1 - wrong / len(te)):.1f}%")

features = ["visits", "basket_size", "returns", "age", "spend"]
tr = pd.read_csv(os.path.join(here, "segments_train.csv"))
te = pd.read_csv(os.path.join(here, "segments_test.csv"))
# The graph: a Standard Scaler fitted on the training rows, applied to the
# test rows (its State link), then an SVM (C 1, rbf).
scaler = StandardScaler().fit(tr[features])
svm = SVC(C=1.0, probability=True, random_state=0).fit(scaler.transform(tr[features]), tr["segment"])
wrong = int((svm.predict(scaler.transform(te[features])) != te["segment"]).sum())
print(f"segments, Standard Scaler + SVM (C 1, rbf): {len(te)} test rows, {wrong} wrong, accuracy {100 * (1 - wrong / len(te)):.1f}%")
raw = SVC(C=1.0).fit(tr[features], tr["segment"])
wrong = int((raw.predict(te[features]) != te["segment"]).sum())
print(f"segments, SVM on the raw columns: {wrong} wrong")
print("segments, training medians:", {f: round(float(v), 4) for f, v in zip(features, np.median(tr[features], axis=0))})
pca = PCA(2).fit(StandardScaler().fit_transform(tr[features]))
print("segments, PCA of the training rows (scaled):", (100 * pca.explained_variance_ratio_).round(1))

# The network graph (decision_boundary_mlp.cyxgraph): a reference from
# scikit-learn with the same shape, scaling and optimiser on all 320 training
# rows (the Engine trains on 280 and validates on 40).
tr = pd.read_csv(os.path.join(here, "moons_train.csv"))
te = pd.read_csv(os.path.join(here, "moons_test.csv"))
scaler = StandardScaler().fit(tr[["x1", "x2"]])
mlp = MLPClassifier(hidden_layer_sizes=(16, 16), activation="relu", solver="adam", learning_rate_init=0.01,
                    batch_size=32, max_iter=60, random_state=7).fit(scaler.transform(tr[["x1", "x2"]]), tr["label"])
wrong = int((mlp.predict(scaler.transform(te[["x1", "x2"]])) != te["label"]).sum())
print(f"moons, MLP 16-16 (scikit-learn reference for the network graph): {len(te)} test rows, {wrong} wrong, "
      f"accuracy {100 * (1 - wrong / len(te)):.1f}%")
