"""Built-in classification losses and Python subclasses of pycyxwiz.Loss.

Mean squared error and softmax cross entropy written only in Python give the
built-in losses' values and gradients; gradcheck_loss passes them and fails a
loss whose backward forgets the mean scaling. @nodes.loss describes a loss as a
node: its pins, its target kind, settings, the check and the bundle entry.
Run with the Python that
pycyxwiz was built for:

    python test_python_losses.py <folder holding pycyxwiz> [<folder of its DLLs>]

Exit code 0 when every check passes.
"""
import json
import math
import os
import shutil
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pycyxwiz_test_env import Checks, import_pycyxwiz  # noqa: E402

cyx = import_pycyxwiz()
from pycyxwiz import nodes  # noqa: E402
check = Checks()


def tensor(shape, data, dtype=cyx.DataType.Float32):
    t = cyx.Tensor(shape, dtype)
    for i, x in enumerate(data):
        t.set(i, x)
    return t


def largest_difference(a, b):
    if a.num_elements() != b.num_elements():
        return math.inf
    # Linear indexing reuses each tensor's first host read. Reshaping per
    # element discarded that buffer and downloaded the entire tensor again.
    worst = 0.
    for i in range(a.num_elements()):
        error = abs(a.at(i) - b.at(i))
        if not math.isfinite(error):
            return math.inf
        worst = max(worst, error)
    return worst


class MeanSquaredError(cyx.Loss):
    """mean((p - t)^2)"""

    def forward(self, predictions, targets):
        d = predictions - targets
        return (d * d).mean()

    def backward(self, predictions, targets):
        return (predictions - targets) * (2.0 / predictions.num_elements())


class SoftmaxCrossEntropy(cyx.Loss):
    """mean over rows of -sum(t * log softmax(p)); targets one-hot"""

    @staticmethod
    def softmax(p):
        last = p.num_dimensions() - 1
        e = (p - p.max(last, True)).exp()
        return e / e.sum(last, True)

    def forward(self, predictions, targets):
        rows = predictions.num_elements() // predictions.shape()[-1]
        return (targets * self.softmax(predictions).log()).sum() * (-1.0 / rows)

    def backward(self, predictions, targets):
        rows = predictions.num_elements() // predictions.shape()[-1]
        return (self.softmax(predictions) - targets) * (1.0 / rows)


@nodes.loss("com.example.losses", "Huber", "1.0.0", target="continuous")
class Huber(cyx.Loss):
    """Squared below delta, linear above"""
    delta = nodes.Param(float, default=1.0, min=0.01, description="Where the loss turns linear")

    def forward(self, predictions, targets):
        d = (predictions - targets).abs()
        # q=d gives d^2/2, q=delta gives delta*(d-delta/2).
        q = d.clip(0., self.delta)
        return (q * (d - q * 0.5)).mean()

    def backward(self, predictions, targets):
        d = predictions - targets
        return d.clip(-self.delta, self.delta) * (1.0 / predictions.num_elements())


@nodes.loss("com.example.losses", "SoftmaxCE", "1.0.0")
class SoftmaxCE(SoftmaxCrossEntropy):
    """Softmax cross entropy over one-hot targets"""


class ForgetsTheMean(MeanSquaredError):
    def backward(self, predictions, targets):
        return (predictions - targets) * 2.0


class Broken(cyx.Loss):
    def forward(self, predictions, targets):
        raise ValueError("no loss today")

    def backward(self, predictions, targets):
        return predictions


print("1. a Python loss is a pycyxwiz.Loss")
mse = MeanSquaredError()
check(isinstance(mse, cyx.Loss), "MeanSquaredError is a pycyxwiz.Loss")
check(isinstance(cyx._loss_address(mse), int) and cyx._loss_address(mse) != 0, "_loss_address gives its address")
check(mse.get_name() == "MeanSquaredError", "its name is the class name: " + mse.get_name())

print("2. the same numbers as the built-in losses")
check(math.isinf(largest_difference(tensor([2], [0., math.nan]), tensor([2], [0., 1.]))),
      "a non-finite difference after a matching element must fail")
# Fixed mixed-sign inputs include tied logits and correct and incorrect top classes.
p = tensor([4, 3], [1.5, 0., -1., 0.5, 0.5, -1.75, -1., 1.25, 1., -0.25, -0.5, 1.75])
t = tensor([4, 3], [0., .25, -.5, .75, -.25, .5, -.75, .625, -.125, .25, -.5, 1.])
builtin = cyx.MSELoss()
forward = largest_difference(mse.forward(p, t), builtin.forward(p, t))
backward = largest_difference(mse.backward(p, t), builtin.backward(p, t))
check(forward < 1e-5 and backward < 1e-5, "MSE = MSELoss (forward %.1e, gradient %.1e)" % (forward, backward))

labels = cyx.Tensor([4, 3])
for row, c in enumerate([0, 2, 1, 2]):
    labels.set(row, c, 1.0)
ce = SoftmaxCrossEntropy()
builtin_ce = cyx.CrossEntropyLoss()
forward = largest_difference(ce.forward(p, labels), builtin_ce.forward(p, labels))
backward = largest_difference(ce.backward(p, labels), builtin_ce.backward(p, labels))
check(forward < 1e-5 and backward < 1e-5,
      "softmax cross entropy = CrossEntropyLoss (forward %.1e, gradient %.1e)" % (forward, backward))

print("3. gradcheck_loss")
result = cyx.gradcheck_loss(MeanSquaredError, targets="values")
check(result.passed, "MSE passes with value targets: %s" % result)
result = cyx.gradcheck_loss(SoftmaxCrossEntropy, targets="one_hot")
check(result.passed, "softmax cross entropy passes with one-hot targets: %s" % result)
result = cyx.gradcheck_loss(ForgetsTheMean, targets="values")
check(not result.passed and not result.error, "a backward without the mean scaling fails: %s" % result)
result = cyx.gradcheck_loss(Broken)
check(not result.passed and "no loss today" in result.error and "Broken.forward" in result.error,
      "a Python error is reported with the class and method: %s" % result.error)
try:
    cyx.gradcheck_loss(MeanSquaredError, targets="weights")
    check(False, "unknown target kinds are refused")
except ValueError as e:
    check("one_hot" in str(e), "unknown target kinds are refused: %s" % e)


def unexpected_factory(*args):
    raise AssertionError("invalid options reached the factory")


for checker in (cyx.gradcheck_loss, cyx.gradcheck):
    for options, message in (({"input_shapes": [[]]}, "shape"),
                             ({"input_shapes": [[1, 2], [2, 0]]}, "positive dimensions"),
                             ({"input_shapes": [[sys.maxsize, 3]]}, "overflow"),
                             ({"input_shapes": [[sys.maxsize]]}, "buffer size"),
                             ({"step": 1e-90}, "step"),
                             ({"step": math.nan}, "step"),
                             ({"tolerance": math.inf}, "tolerance"),
                             ({"input_range": -1.}, "input_range")):
        result = checker(unexpected_factory, **options)
        check(not result.passed and message in result.error,
              "%s validates %s before creating the node" % (checker.__name__, options))

result = cyx.gradcheck_loss(MeanSquaredError, targets="values", input_shapes=[[1, 2]], step=1e-25)
check(not result.passed and "distinct finite Float32" in result.error,
      "a perturbation which rounds back to the original value cannot verify a gradient")

print("4. @nodes.loss")
check(nodes.is_loss(Huber) and nodes.is_node(Huber) and not nodes.is_loss(MeanSquaredError), "is_loss")
info = nodes.describe(Huber)
check(info["role"] == "loss" and info["tier"] == "loss" and info["target"] == "continuous"
      and info["category"] == "Loss", "describe: role, tier, target, category")
check(info["inputs"] == [{"name": "Predictions", "type": "Tensor"}, {"name": "Targets", "type": "Labels"}]
      and info["outputs"] == [{"name": "Loss", "type": "Loss"}] and "shape_rule" not in info,
      "describe: the built-in losses' pins and no shape rule")
check([q["name"] for q in info["parameters"]] == ["delta"], "describe: its setting")
check(nodes.describe(SoftmaxCE)["target"] == "categorical", "the default target is categorical")

huber = nodes.create(Huber, {"delta": "0.5"})
check(isinstance(huber, cyx.Loss) and abs(huber.delta - 0.5) < 1e-9, "create converts the setting")
try:
    nodes.create(Huber, {"delta": "0"})
    check(False, "a setting below its minimum is refused")
except ValueError as e:
    check("at least" in str(e), "a setting below its minimum is refused: %s" % e)
for cls, kind in ((Huber, "values"), (SoftmaxCE, "one-hot")):
    result = nodes.gradcheck(cls)
    check(result.passed, "%s passes the check with %s targets: %s" % (cls.__name__, kind, result))
try:
    nodes.output_shape(Huber, {}, [3])
    check(False, "a loss has no output shape")
except TypeError as e:
    check("is a loss" in str(e), "a loss has no output shape: %s" % e)

for bad, expected in (
        (lambda: nodes.loss("com.example.losses", "X", "1.0.0")(type("OnlyForward", (cyx.Loss,), {
            "forward": lambda s, p, t: p})), "needs backward"),
        (lambda: nodes.loss("com.example.losses", "X", "1.0.0")(type("NotALoss", (cyx.Module,), {})),
         "subclass of pycyxwiz.Loss"),
        (lambda: nodes.loss("com.example.losses", "X", "1.0.0", target="ranked")(MeanSquaredError), "target"),
        (lambda: nodes.node("com.example.losses", "X", "1.0.0", role="loss")(type("M", (cyx.Module,), {
            "forward": lambda s, x: x, "backward": lambda s, g: g})), "role")):
    try:
        bad()
        check(False, "refused: " + expected)
    except (TypeError, ValueError) as e:
        check(expected in str(e), "refused (%s): %s" % (expected, e))

folder = tempfile.mkdtemp(prefix="cyxwiz_losses_")
try:
    path = nodes.bundle(Huber, SoftmaxCE, folder=folder, name="my-losses")
    with open(os.path.join(path, "node.json"), encoding="utf-8") as handle:
        manifest = json.load(handle)
    entries = {n["name"]: n for n in manifest["nodes"]}
    check(set(entries) == {"Huber", "SoftmaxCE"}, "the bundle lists both losses")
    check(entries["Huber"]["role"] == "loss" and entries["Huber"]["target"] == "continuous"
          and "shape_rule" not in entries["Huber"] and len(entries["Huber"]["inputs"]) == 2,
          "a loss entry: role, target, two inputs, no shape rule")
    check(all(n["verification"]["status"] == "passed" for n in manifest["nodes"]),
          "both are recorded as passing the check")
finally:
    shutil.rmtree(folder, ignore_errors=True)

print("5. class-index losses")
check(cyx.Reduction.None_ == getattr(cyx.Reduction, "None") and cyx.None_ == cyx.WarmupType.None_,
      "unreduced loss alias preserves the original reduction and warmup names")


def matches(actual, shape, expected):
    return (actual.shape() == shape and actual.num_elements() == len(expected)
            and all(math.isclose(actual.at(i), x, rel_tol=1e-5, abs_tol=1e-6)
                    for i, x in enumerate(expected)))


# NLL selects one log probability per token. The second token has zero
# probability for its non-target classes and must be ignored entirely.
ln2 = math.log(2)
logs = tensor([2, 2, 3], [-ln2, -2*ln2, -2*ln2, -math.inf, 0, -math.inf,
                          -2*ln2, math.log(0.625), -3*ln2, -ln2, -2*ln2, -2*ln2])
for name, loss, ignore, dtype, terms, divisor in (
        ("default", cyx.NLLLoss(), -100, cyx.DataType.Int64, [2*ln2], 3),
        ("mean", cyx.NLLLoss(ignore_index=1, reduction=cyx.Reduction.Mean), 1, cyx.DataType.Int32, [2*ln2], 2),
        ("sum", cyx.NLLLoss(cyx.Reduction.Sum, 1), 1, cyx.DataType.Int32, [4*ln2], 1),
        ("none", cyx.NLLLoss(cyx.Reduction.None_, 1), 1, cyx.DataType.Int64, [ln2, 0, 3*ln2, 0], 1)):
    ids = tensor([2, 2], [0, ignore, 2, 1], dtype)
    gradient = [0.] * 12
    gradient[0] = gradient[8] = -1. / divisor
    if ignore != 1:
        gradient[10] = -1. / divisor
    check(matches(loss.forward(logs, ids), [2, 2] if name == "none" else [1], terms)
          and matches(loss.backward(logs, ids), logs.shape(), gradient), "NLL loss and gradient " + name)

ignored = tensor([2, 2], [-100] * 4, cyx.DataType.Int32)
check(math.isnan(cyx.NLLLoss().forward(logs, ignored).at(0))
      and matches(cyx.NLLLoss().backward(logs, ignored), logs.shape(), [0.] * 12),
      "an all-ignored NLL mean is NaN with zero gradient")


def focal_terms(scores, alpha, gamma):
    # Two binary rows with target classes 0 and 1, respectively.
    probabilities = [1 / (1 + math.exp(scores[j] - scores[i])) for i, j in ((0, 1), (3, 2))]
    return [-alpha * (1 - p)**gamma * math.log(p) for p in probabilities]


scores = [0., 0., math.log(3), 0.]
logits = tensor([2, 2], scores)
ids = tensor([2], [0, 1], cyx.DataType.Int32)
for name, loss, alpha, gamma, divisor in (
        ("default", cyx.FocalLoss(), .25, 2., 2),
        ("two arguments", cyx.FocalLoss(.5, .75), .5, .75, 2),
        ("mean", cyx.FocalLoss(reduction=cyx.Reduction.Mean), .25, 2., 2),
        ("sum", cyx.FocalLoss(.5, .75, cyx.Reduction.Sum), .5, .75, 1),
        ("none", cyx.FocalLoss(reduction=cyx.Reduction.None_), .25, 2., 1)):
    terms = focal_terms(scores, alpha, gamma)
    expected = terms if name == "none" else [sum(terms) / divisor]
    # Differentiate the scalar Python formula independently of the SDK.
    gradient = []
    h = 1e-5
    for i in range(len(scores)):
        high, low = scores.copy(), scores.copy()
        high[i] += h
        low[i] -= h
        difference = sum(focal_terms(high, alpha, gamma)) - sum(focal_terms(low, alpha, gamma))
        gradient.append(difference / (2 * h * divisor))
    check(matches(loss.forward(logits, ids), [len(expected)], expected)
          and matches(loss.backward(logits, ids), logits.shape(), gradient), "focal loss and gradient " + name)

bad_targets = ((cyx.Tensor([2]), "Int32 or Int64"),
               (tensor([2], [0, 1 << 32], cyx.DataType.Int64), "4294967296"))
for loss in (cyx.NLLLoss(), cyx.FocalLoss()):
    for operation in (loss.forward, loss.backward):
        for bad_ids, detail in bad_targets:
            try:
                operation(logits, bad_ids)
                check(False, "invalid class IDs accepted by " + loss.get_name())
            except (ValueError, RuntimeError) as error:
                check(detail in str(error), "%s %s rejects invalid IDs (%s)" %
                      (loss.get_name(), operation.__name__, detail))

check.finish("test_python_losses")
