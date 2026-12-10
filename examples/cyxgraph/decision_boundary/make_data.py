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
"""
import os

import numpy as np
import pandas as pd
from sklearn.datasets import make_moons
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split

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
