"""Classical supervised model references from scikit-learn (TOFIX145 Group C, classic ML on the device).

Writes ../fixtures/classic_ml_sklearn.json for test_computation_truth_classic_ml:
    py -3.14 generate_classic_ml_fixtures.py

Classes are 0..k-1 (sklearn's sorted classes_). Each case carries the training rows, labels, held-out rows, the
fitted parameters and predict / predict_proba on both.

"boosted_numbers" (TOFIX274 274.2b1): Gradient Boosting with the objective numbers against
GradientBoostingRegressor(loss="squared_error", criterion="squared_error", subsample=1.0, max_features=None).
"""
import json
from pathlib import Path

import numpy as np
from sklearn import __version__ as sklearn_version
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC, SVR
from scipy.optimize import minimize


def blobs(rng, centers, spread, per_class):
    x, y = [], []
    for label, center in enumerate(centers):
        x.append(rng.normal(center, spread, size=(per_class, len(center))))
        y.append(np.full(per_class, label))
    return np.vstack(x), np.concatenate(y)


def gaussian_nb_case(label, x, y, x_test, var_smoothing=1e-9):
    model = GaussianNB(var_smoothing=var_smoothing).fit(x, y)
    return {
        "op": "gaussian_nb",
        "label": label,
        "x": x.tolist(),
        "y": y.astype(int).tolist(),
        "x_test": x_test.tolist(),
        "n_classes": int(len(model.classes_)),
        "var_smoothing": var_smoothing,
        "theta": model.theta_.tolist(),
        "var": model.var_.tolist(),
        "class_prior": model.class_prior_.tolist(),
        "epsilon": float(model.epsilon_),
        "predict": model.predict(x).astype(int).tolist(),
        "predict_proba": model.predict_proba(x).tolist(),
        "predict_test": model.predict(x_test).astype(int).tolist(),
        "predict_proba_test": model.predict_proba(x_test).tolist(),
    }


def knn_case(label, x, y, x_test, n_neighbors, weights, metric):
    model = KNeighborsClassifier(n_neighbors=n_neighbors, weights=weights, metric=metric, algorithm="brute").fit(x, y)
    return {
        "op": "knn",
        "label": label,
        "x": x.tolist(),
        "y": y.astype(int).tolist(),
        "x_test": x_test.tolist(),
        "n_classes": int(len(model.classes_)),
        "n_neighbors": n_neighbors,
        "weights": weights,
        "metric": metric,
        "predict": model.predict(x).astype(int).tolist(),
        "predict_proba": model.predict_proba(x).tolist(),
        "predict_test": model.predict(x_test).astype(int).tolist(),
        "predict_proba_test": model.predict_proba(x_test).tolist(),
    }


def logistic_case(label, x, y, x_test, C):
    # Converged far past the default tol so the reference is the optimum itself.
    model = LogisticRegression(C=C, solver="lbfgs", tol=1e-12, max_iter=100000).fit(x, y)
    return {
        "op": "logistic",
        "label": label,
        "x": x.tolist(),
        "y": y.astype(int).tolist(),
        "x_test": x_test.tolist(),
        "n_classes": int(len(model.classes_)),
        "C": C,
        "coef": model.coef_.tolist(),
        "intercept": model.intercept_.tolist(),
        "predict": model.predict(x).astype(int).tolist(),
        "predict_proba": model.predict_proba(x).tolist(),
        "predict_test": model.predict(x_test).astype(int).tolist(),
        "predict_proba_test": model.predict_proba(x_test).tolist(),
    }


def svc_case(label, x, y, x_test, **params):
    # tol far below the default so both solvers land on the same optimum.
    model = SVC(tol=1e-9, decision_function_shape="ovo", **params).fit(x, y)
    dec = model.decision_function(x_test)
    if len(model.classes_) == 2:
        dec = -dec  # sklearn flips the binary sign; libsvm's first class is positive
    return {
        "op": "svc",
        "label": label,
        "x": x.tolist(),
        "y": y.astype(int).tolist(),
        "x_test": x_test.tolist(),
        "n_classes": int(len(model.classes_)),
        "params": {k: v for k, v in params.items()},
        "gamma_value": float(model._gamma),
        "n_support": model.n_support_.tolist(),
        "predict": model.predict(x).astype(int).tolist(),
        "predict_test": model.predict(x_test).astype(int).tolist(),
        "decision_test": np.asarray(dec).reshape(len(x_test), -1).tolist(),
    }


def svc_proba_case(label, x, y, x_test, random_state, **params):
    # SVC(probability=True): Platt sigmoids fitted per class pair on 5-fold
    # cross-validated decision values; the folds come from libsvm's generator
    # seeded with RandomState(random_state).randint(2**31 - 1).
    model = SVC(tol=1e-9, probability=True, random_state=random_state, **params).fit(x, y)
    seed = int(np.random.RandomState(random_state).randint(np.iinfo("i").max))
    return {
        "op": "svc_proba",
        "label": label,
        "x": x.tolist(),
        "y": y.astype(int).tolist(),
        "x_test": x_test.tolist(),
        "n_classes": int(len(model.classes_)),
        "params": {k: v for k, v in params.items()},
        "gamma_value": float(model._gamma),
        "random_state": random_state,
        "libsvm_seed": seed,
        "prob_a": model.probA_.tolist(),
        "prob_b": model.probB_.tolist(),
        "predict": model.predict(x).astype(int).tolist(),
        "predict_proba": model.predict_proba(x).tolist(),
        "predict_proba_test": model.predict_proba(x_test).tolist(),
    }


def svr_case(label, x, t, x_test, **params):
    model = SVR(tol=1e-9, **params).fit(x, t)
    case = {
        "op": "svr",
        "label": label,
        "x": x.tolist(),
        "t": t.tolist(),
        "x_test": x_test.tolist(),
        "params": {k: v for k, v in params.items()},
        "gamma_value": float(model._gamma),
        "n_support": int(len(model.support_)),
        "intercept": float(model.intercept_[0]),
        "predict": model.predict(x).tolist(),
        "predict_test": model.predict(x_test).tolist(),
        "reference": "scikit-learn",
    }
    if params.get("kernel") == "linear":
        # libsvm can stop short of the optimum here: polish its (w, b) on the
        # primal 0.5 |w|^2 + C sum max(0, |t - w.x - b| - eps) and keep the
        # polished point when it is strictly better.
        C, eps = params.get("C", 1.0), params.get("epsilon", 0.1)

        def primal(v):
            w, b = v[:-1], v[-1]
            return 0.5 * w @ w + C * np.maximum(np.abs(t - x @ w - b) - eps, 0.0).sum()

        start = np.r_[model.coef_[0], model.intercept_[0]]
        polished = minimize(primal, start, method="Nelder-Mead",
                            options={"xatol": 1e-13, "fatol": 1e-15, "maxiter": 200000, "maxfev": 200000})
        if polished.fun < primal(start) - 1e-9:
            w, b = polished.x[:-1], polished.x[-1]
            case["reference"] = (f"scipy Nelder-Mead polish of scikit-learn's solution: primal {polished.fun:.10f} "
                                 f"against libsvm's {primal(start):.10f}")
            case["intercept"] = float(b)
            case["predict"] = (x @ w + b).tolist()
            case["predict_test"] = (x_test @ w + b).tolist()
    return case


def boosted_numbers_case(label, x, t, x_test, held_out, n_estimators, learning_rate, max_depth,
                         min_samples_split, min_samples_leaf):
    """GradientBoostingRegressor on squared error, fitted with random_state 0..7.

    The Engine's trees follow the classic boosting tree: a mean start, mean-residual leaves, squared-error
    splits at the midpoint of neighbouring values, and the stop rules depth, rows < min_samples_split and
    rows <= 2 * min_samples_leaf. The asserts below keep each case inside what both agree on: no split of a
    node with exactly 2 * min_samples_leaf rows (scikit-learn splits it, the Engine does not), no split whose
    gain is near the Engine's floor of 1e-9 of the node's sum of squared residuals, no two feature values
    closer than scikit-learn's FEATURE_THRESHOLD (1e-7, it never splits between them).

    scikit-learn orders the features at random (random_state) even with max_features=None, so a tie between
    two features is broken differently from the Engine (first feature wins). A tie between features that cut
    the training rows into the same two groups leaves the training predictions alone but moves held-out
    ones. So every case asserts the 8 training prediction sets agree, and a case with held_out=True also
    asserts the 8 held-out sets do: only then are its held-out rows compared. "Agree" is within 1e-12: the
    feature order changes the order a sum is added in, so the same trees give predictions that differ in
    the last digits (about 2e-15 here).
    """
    for column in np.asarray(x).T:
        values = np.unique(column)
        assert len(values) < 2 or np.diff(values).min() > 1e-6, f"{label}: two feature values closer than 1e-6"
    params = dict(loss="squared_error", criterion="squared_error", n_estimators=n_estimators,
                  learning_rate=learning_rate, max_depth=max_depth, min_samples_split=min_samples_split,
                  min_samples_leaf=min_samples_leaf, subsample=1.0, max_features=None)
    models = [GradientBoostingRegressor(random_state=seed, **params).fit(x, t) for seed in range(8)]
    train = [m.predict(x) for m in models]
    assert all(np.abs(train[0] - p).max() <= 1e-12 for p in train[1:]), \
        f"{label}: training predictions depend on random_state"
    if held_out:
        test = [m.predict(x_test) for m in models]
        assert all(np.abs(test[0] - p).max() <= 1e-12 for p in test[1:]), \
            f"{label}: held-out predictions depend on random_state (a tie decides a split); compare training rows only"
    for tree in (est[0].tree_ for est in models[0].estimators_):
        for node in range(tree.node_count):
            left, right = tree.children_left[node], tree.children_right[node]
            if left < 0:
                continue
            rows = tree.n_node_samples[node]
            assert rows > 2 * min_samples_leaf, f"{label}: a node of {rows} rows split (2 x min_samples_leaf)"
            # impurity = variance of the node's residuals, value = their mean.
            gain = rows * tree.impurity[node] - tree.n_node_samples[left] * tree.impurity[left] \
                - tree.n_node_samples[right] * tree.impurity[right]
            residual_squares = rows * (tree.impurity[node] + tree.value[node].ravel()[0] ** 2)
            assert gain > 1e-6 * residual_squares, f"{label}: a split gains {gain}, near the Engine's floor"
    case = {
        "label": label,
        "x": np.asarray(x).tolist(),
        "y": np.asarray(t).tolist(),
        "n_estimators": n_estimators,
        "learning_rate": learning_rate,
        "max_depth": max_depth,
        "min_samples_split": min_samples_split,
        "min_samples_leaf": min_samples_leaf,
        "predict": train[0].tolist(),
        "held_out": bool(held_out),
    }
    if held_out:
        case["x_test"] = np.asarray(x_test).tolist()
        case["predict_test"] = test[0].tolist()
    else:
        case["note"] = ("training rows only: with min_samples_leaf 1 small nodes let two features cut the rows "
                        "into the same groups, and scikit-learn breaks such a tie at random")
    return case


def float32_values(values):
    """Exact float32 values written as doubles: the Engine reads features as float32, so does scikit-learn's tree."""
    return np.asarray(values, dtype=np.float32).astype(np.float64)


def boosted_numbers_cases():
    # Their own generator, so the cases above keep their data.
    brng = np.random.default_rng(274)
    x = float32_values(np.round(brng.uniform(-3, 3, size=(160, 4)), 3))
    t = np.sin(x[:, 0]) + 0.5 * x[:, 1] ** 2 - 0.3 * x[:, 2] + 0.2 * x[:, 0] * x[:, 3] + brng.normal(0, 0.2, 160)
    x_test = float32_values(np.round(brng.uniform(-3, 3, size=(40, 4)), 3))
    return [
        boosted_numbers_case("depth 1, min_samples_leaf 1, 60 rounds", x, t, x_test, False,
                             n_estimators=60, learning_rate=0.1, max_depth=1, min_samples_split=2,
                             min_samples_leaf=1),
        boosted_numbers_case("depth 3, min_samples_leaf 5, 40 rounds", x, t, x_test, True,
                             n_estimators=40, learning_rate=0.1, max_depth=3, min_samples_split=2,
                             min_samples_leaf=5),
        boosted_numbers_case("depth 3, min_samples_split 20, min_samples_leaf 5, learning rate 0.3", x, t, x_test,
                             True, n_estimators=30, learning_rate=0.3, max_depth=3, min_samples_split=20,
                             min_samples_leaf=5),
    ]


def main():
    rng = np.random.default_rng(145)
    cases = []

    # Three overlapping classes in 4 features.
    x, y = blobs(rng, [[0, 0, 0, 0], [1.2, 0.8, -0.5, 0.3], [-0.7, 1.5, 0.9, -1.0]], 0.9, 30)
    x_test = rng.normal(0.3, 1.2, size=(25, 4))
    cases.append(gaussian_nb_case("three overlapping classes", x, y, x_test))

    # Two well-separated classes, unequal sizes (priors differ).
    a = rng.normal([-3, 2], 0.5, size=(40, 2))
    b = rng.normal([3, -2], 0.7, size=(15, 2))
    x = np.vstack([a, b])
    y = np.concatenate([np.zeros(40, int), np.ones(15, int)])
    cases.append(gaussian_nb_case("two separated classes, unequal priors", x, y, rng.normal(0, 3, size=(20, 2))))

    # A constant column (zero variance in every class): var_smoothing keeps it finite.
    x, y = blobs(rng, [[0, 5], [2, 5], [4, 5]], 0.6, 12)
    x[:, 1] = 5.0
    cases.append(gaussian_nb_case("constant column, larger smoothing", x, y,
                                  np.column_stack([rng.normal(2, 2, 10), np.full(10, 5.0)]), var_smoothing=1e-3))

    # k-nearest neighbours: each metric and weighting; k = 4 makes vote ties
    # (the first class wins, as in sklearn).
    x, y = blobs(rng, [[0, 0, 0], [1.5, 1.0, -0.5], [-1.0, 1.5, 1.0]], 0.8, 20)
    x_test = rng.normal(0.2, 1.3, size=(30, 3))
    cases.append(knn_case("euclidean uniform k=5", x, y, x_test, 5, "uniform", "euclidean"))
    cases.append(knn_case("euclidean distance k=7", x, y, x_test, 7, "distance", "euclidean"))
    cases.append(knn_case("manhattan uniform k=4 (vote ties)", x, y, x_test, 4, "uniform", "manhattan"))
    cases.append(knn_case("cosine distance k=3", x + 3.0, y, x_test + 3.0, 3, "distance", "cosine"))

    # Logistic regression: binary (one coefficient row) and multinomial, mild and
    # strong L2; features on different scales.
    x, y = blobs(rng, [[0, 0, 0], [1.0, 0.6, -0.4]], 0.9, 40)
    x[:, 2] *= 25.0
    cases.append(logistic_case("binary overlapping C=1", x, y, rng.normal(0.4, 1.2, size=(25, 3)) * [1, 1, 25], 1.0))
    x, y = blobs(rng, [[0, 0, 0, 0], [1.4, 0.7, -0.6, 0.2], [-0.8, 1.3, 0.8, -1.1]], 0.8, 30)
    x_test = rng.normal(0.2, 1.2, size=(30, 4))
    cases.append(logistic_case("multinomial three classes C=1", x, y, x_test, 1.0))
    cases.append(logistic_case("multinomial three classes C=0.05", x, y, x_test, 0.05))

    # Support vector machines: each kernel, gamma scale / auto / number,
    # binary and one-vs-one.
    x, y = blobs(rng, [[0, 0], [1.6, 1.0]], 0.8, 30)
    x_test = rng.normal(0.8, 1.2, size=(25, 2))
    cases.append(svc_case("binary rbf gamma=scale C=1", x, y, x_test, kernel="rbf", C=1.0, gamma="scale"))
    cases.append(svc_case("binary linear C=0.5", x, y, x_test, kernel="linear", C=0.5))
    x, y = blobs(rng, [[0, 0, 0], [1.5, 1.0, -0.5], [-1.0, 1.4, 1.0]], 0.7, 20)
    x_test = rng.normal(0.2, 1.2, size=(30, 3))
    cases.append(svc_case("three classes rbf gamma=0.5 C=10", x, y, x_test, kernel="rbf", C=10.0, gamma=0.5))
    cases.append(svc_case("three classes poly degree 3 gamma=auto coef0=1", x, y, x_test,
                          kernel="poly", C=1.0, degree=3, gamma="auto", coef0=1.0))
    cases.append(svc_case("three classes sigmoid gamma=0.1 coef0=0.5", x, y, x_test,
                          kernel="sigmoid", C=1.0, gamma=0.1, coef0=0.5))
    x = rng.uniform(-3, 3, size=(60, 2))
    t = np.sin(x[:, 0]) + 0.3 * x[:, 1] + rng.normal(0, 0.1, 60)
    x_test = rng.uniform(-3, 3, size=(25, 2))
    cases.append(svr_case("svr rbf eps=0.1 C=1", x, t, x_test, kernel="rbf", C=1.0, epsilon=0.1, gamma="scale"))
    cases.append(svr_case("svr linear eps=0.2 C=10", x, t, x_test, kernel="linear", C=10.0, epsilon=0.2))

    # SVC probabilities (TOFIX145 follow-up): their own generator, so the cases
    # above keep their data.
    prng = np.random.default_rng(145)
    x, y = blobs(prng, [[0, 0], [1.4, 0.9]], 0.9, 30)
    x_test = prng.normal(0.7, 1.3, size=(25, 2))
    cases.append(svc_proba_case("proba binary rbf C=1", x, y, x_test, 0, kernel="rbf", C=1.0, gamma="scale"))
    x, y = blobs(prng, [[0, 0, 0], [1.5, 1.0, -0.5], [-1.0, 1.4, 1.0]], 0.8, 20)
    x_test = prng.normal(0.2, 1.2, size=(30, 3))
    cases.append(svc_proba_case("proba three classes rbf C=10", x, y, x_test, 42, kernel="rbf", C=10.0, gamma=0.5))
    cases.append(svc_proba_case("proba three classes linear C=1", x, y, x_test, 7, kernel="linear", C=1.0))

    boosted = boosted_numbers_cases()
    out = {"sklearn": sklearn_version, "cases": cases, "boosted_numbers": boosted}
    path = Path(__file__).resolve().parent.parent / "fixtures" / "classic_ml_sklearn.json"
    path.write_text(json.dumps(out, indent=1))
    print(f"wrote {path} ({len(cases)} cases and {len(boosted)} boosted numbers cases, "
          f"scikit-learn {sklearn_version})")


if __name__ == "__main__":
    main()
