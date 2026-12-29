"""Compare manual PyCyxWiz optimizer updates to PyTorch CPU on the selected ArrayFire device."""
import argparse
import os
from pathlib import Path
import sys

from arrayfire_test_device import activate_device, add_device_arguments

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--runtime", type=Path, required=True)
parser.add_argument("--dll-dir", action="append", type=Path, default=[])
add_device_arguments(parser)
args = parser.parse_args()
sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "cyxwiz-backend/python/tests"))
from pycyxwiz_test_env import import_pycyxwiz

os.environ["CYXWIZ_TEST_ARRAYFIRE_BACKEND"] = args.backend
os.environ[f"CYXWIZ_{args.backend.upper()}_TEST_DEVICE"] = str(args.device)
dirs = [str(p.resolve()) for p in args.dll_dir]
os.environ["PATH"] = os.pathsep.join([*dirs, os.environ["PATH"]])
if os.name == "nt":
    handles = [os.add_dll_directory(d) for d in dirs]
cx = import_pycyxwiz(str(args.runtime.resolve()), str(args.runtime.resolve()))
device = activate_device(cx, args)

import numpy as np
import torch

torch.set_num_threads(1)
lr = 0.03


def compare(name, native, make_reference):
    # Keep several references to the same Python object, as a custom loop does.
    start = np.array([[1, 0, -1], [0.5, -0.75, 2]], np.float32)
    params = {"weight": cx.Tensor.from_numpy(start), "bias": cx.Tensor.ones([3])}
    refs = dict(params)
    expected = {k: torch.tensor(v.to_numpy(), requires_grad=True) for k, v in params.items()}
    reference = make_reference(list(expected.values()))
    worst = 0
    for step in range(8):
        native.zero_grad()
        reference.zero_grad(set_to_none=True)
        gradients = {}
        for key, var in expected.items():
            if key == "bias" and step in (0, 3, 4):
                continue  # Missing and zero gradients have different optimizer semantics.
            g = torch.arange(1, var.numel() + 1, dtype=torch.float32).reshape(var.shape)
            var.grad = g * (0 if step == 5 else (-1)**step * 0.025)
            gradients[key] = cx.Tensor.from_numpy(var.grad.numpy())
        native.step(params, gradients)
        reference.step()
        for key, var in expected.items():
            assert params[key] is refs[key]
            if key in gradients:
                np.testing.assert_array_equal(gradients[key].to_numpy(), var.grad.numpy())
            actual = refs[key].to_numpy()
            np.testing.assert_allclose(actual, var.detach().numpy(), atol=2e-6, rtol=2e-5,
                                       err_msg=f"{name} {key} step {step + 1}")
            worst = max(worst, np.max(abs(actual - var.detach().numpy())))
        assert device.is_active()
    print(name, "8 steps, max abs error", float(worst), flush=True)


compare("GD", cx.SGD(lr), lambda p: torch.optim.SGD(p, lr))
compare("SGD", cx.SGD(lr, 0.8), lambda p: torch.optim.SGD(p, lr, momentum=0.8))
compare("Nesterov", cx.SGD(lr, 0.8, 0.02, True),
        lambda p: torch.optim.SGD(p, lr, momentum=0.8, weight_decay=0.02, nesterov=True))
compare("Adam", cx.Adam(lr), lambda p: torch.optim.Adam(p, lr))
compare("AdamW", cx.AdamW(lr), lambda p: torch.optim.AdamW(p, lr))
compare("NAdam", cx.NAdam(lr), lambda p: torch.optim.NAdam(p, lr))
compare("RMSprop", cx.RMSprop(lr, 0.99, 1e-8, 0.7), lambda p: torch.optim.RMSprop(p, lr, momentum=0.7))
compare("AdaGrad", cx.AdaGrad(lr), lambda p: torch.optim.Adagrad(p, lr))
compare("Adadelta factory", cx.create_optimizer(cx.OptimizerType.Adadelta, lr),
        lambda p: torch.optim.Adadelta(p, lr))

def dense(name, **options):
    return cx.DenseOptimizer(getattr(cx.OptimizerType, name), lr, options)


compare("Adamax", dense("Adamax", weight_decay=0.02),
        lambda p: torch.optim.Adamax(p, lr, weight_decay=0.02))
compare("RAdam", dense("RAdam", weight_decay=0.02),
        lambda p: torch.optim.RAdam(p, lr, weight_decay=0.02))
compare("Adafactor", dense("Adafactor", weight_decay=0.02),
        lambda p: torch.optim.Adafactor(p, lr, weight_decay=0.02))
compare("ASGD", dense("ASGD", weight_decay=0.02, t0=2),
        lambda p: torch.optim.ASGD(p, lr, weight_decay=0.02, t0=2))
compare("Rprop", dense("Rprop", eta_plus=1.35),
        lambda p: torch.optim.Rprop(p, lr, etas=(0.5, 1.35)))


def compare_tensor_equations(name, native):
    # Independent torch equations for algorithms without a stock optimizer
    # or with a deliberate CyxWiz variant. Include tall, wide, zero and
    # convolutional tensors, plus a bias skipped for the first two steps.
    rng = np.random.default_rng(319)
    shapes = [(7, 3), (3, 7), (3, 2, 4, 5), (5,), (2, 1, 3)]
    weights = [torch.tensor(rng.standard_normal(s), dtype=torch.float32) for s in shapes]
    weights[-1].zero_()
    params = {str(i): cx.Tensor.from_numpy(x.numpy().copy()) for i, x in enumerate(weights)}
    m, v = ([torch.zeros_like(w) for w in weights] for _ in range(2))
    counts = [0] * len(weights)
    worst = 0
    for step in range(9):
        gradients = {}
        for i, x in enumerate(weights):
            if x.ndim == 1 and step < 2:
                continue
            counts[i] += 1
            grad = torch.tensor(rng.standard_normal(x.shape), dtype=torch.float32)
            if step in (0, 5):
                grad.zero_()
            gradients[str(i)] = cx.Tensor.from_numpy(grad.numpy().copy())
            if name == "Lion":
                direction = torch.sign(m[i].lerp(grad, 0.1))
                m[i].lerp_(grad, 0.01)
                x.mul_(1 - lr * 0.02).add_(direction, alpha=-lr)
            elif name == "LARS":
                ratio = 1.0
                if x.norm() and grad.norm():
                    ratio = 0.015 * x.norm() / (grad.norm() + 0.02 * x.norm() + 1e-8)
                m[i].mul_(0.9).add_(ratio * (grad + 0.02 * x))
                x.add_(m[i], alpha=-lr)
            elif name == "Muon" and x.ndim == 2:
                m[i].lerp_(grad, 0.05)
                y = grad.lerp(m[i], 0.95)
                tall = x.size(0) > x.size(1)
                if tall:
                    y = y.T
                y = y / y.norm().clamp(min=1e-7)
                for _ in range(5):
                    gram = y @ y.T
                    y = 3.4445 * y + (2.0315 * (gram @ gram) - 4.775 * gram) @ y
                scale = max(1, x.size(0) / x.size(1)) ** 0.5
                x.mul_(1 - lr * 0.1).add_(y.T if tall else y, alpha=-lr * scale)
            elif name == "Adafactor":
                # Exercise last-two-axis factoring for tensors above rank 2.
                if not isinstance(v[i], torch.optim.Adafactor):
                    m[i] = torch.nn.Parameter(x.clone())
                    v[i] = torch.optim.Adafactor([m[i]], lr, weight_decay=0.02)
                m[i].grad = grad
                v[i].step()
                x.copy_(m[i].detach())
            else:
                # LAMB uses the global step. Muon's non-matrices use AdamW
                # with individual counters when a gradient is absent.
                t = step + 1 if name == "LAMB" else counts[i]
                b1, b2 = float(np.float32(0.9)), float(np.float32(0.999))
                m[i].lerp_(grad, 1 - b1)
                v[i].lerp_(grad.square(), 1 - b2)
                eps = 1e-6 if name == "LAMB" else 1e-7
                direction = (m[i] / (1 - b1**t)) / ((v[i] / (1 - b2**t)).sqrt() + eps)
                if name == "LAMB":
                    direction += 0.02 * x
                    ratio = x.norm() / direction.norm() if x.norm() and direction.norm() else 1.0
                    x.sub_(lr * ratio * direction)
                else:
                    x.mul_(1 - lr * 0.1).sub_(lr * direction)
        native.step(params, gradients)
        for key, param in params.items():
            actual, ref = param.to_numpy(), weights[int(key)].numpy()
            tol = 1e-5 if name == "Muon" else 3e-6
            np.testing.assert_allclose(actual, ref, atol=tol, rtol=2e-5,
                                       err_msg=f"{name} tensor {key} step {step + 1}")
            worst = max(worst, np.max(abs(actual - ref)))
        assert device.is_active()
    print(name, "9 mixed-rank steps, max abs error", float(worst), flush=True)


compare_tensor_equations("Lion", dense("Lion", weight_decay=0.02))
compare_tensor_equations("LARS", dense("LARS", weight_decay=0.02, trust_coefficient=0.015))
compare_tensor_equations("Adafactor", dense("Adafactor", weight_decay=0.02))
compare_tensor_equations("Muon", dense("Muon"))
compare_tensor_equations("LAMB", cx.LAMB(lr, 0.9, 0.999, 1e-6, 0.02))

for kind, key, bad in [("Adafactor", "epsilon", 1e-30), ("Muon", "ns_steps", 1.00000001),
                       ("Lion", "beta2", 0.999999999), ("Rprop", "eta_minus", 1.0),
                       ("LARS", "typo", 0.2), ("Adamax", "weight_decay", float("nan"))]:
    with np.testing.assert_raises(ValueError):
        dense(kind, **{key: bad})

# Invalid calls must leave every Python tensor usable, and no partial update.
weight, bias = cx.Tensor.ones([2]), cx.Tensor.ones([1])
params = {"a": weight, "z": bias}
grad = cx.Tensor.ones([2])
opt = cx.SGD(0.1, 0.5)
with np.testing.assert_raises(ValueError):
    opt.step(params, {"a": grad, "z": grad})
with np.testing.assert_raises(ValueError):
    opt.step({"a": weight, "b": weight}, {"a": grad, "b": grad})
np.testing.assert_array_equal(weight.to_numpy(), np.ones(2))
np.testing.assert_array_equal(bias.to_numpy(), np.ones(1))
opt.step(params, {"a": grad})
np.testing.assert_allclose(weight.to_numpy(), [0.9, 0.9])
np.testing.assert_array_equal(bias.to_numpy(), np.ones(1))

# A scalar LAMB step scales by the weight norm. The warmup starts at LR 0.
w = cx.Tensor.ones([1])
g = {"w": cx.Tensor.ones([1])}
cx.LAMB(0.1).step({"w": w}, g)
np.testing.assert_allclose(w.to_numpy(), [0.9])
warmup = cx.create_lr_warmup(cx.OptimizerType.SGD, 0.1, 2)
for value in (0.9, 0.85, 0.75):
    warmup.step({"w": w}, g)
    np.testing.assert_allclose(w.to_numpy(), [value], atol=1e-6)
assert device.is_active()
print("PASS alias and shape refusal, recovery, LAMB and warmup")

# Conversion and overflow checks must also preserve the caller's Tensor
# when a Python scheduler changes a previously valid optimizer.
with np.testing.assert_raises(ValueError):
    cx.Adam(lr, beta1=1.0 - 1e-10)
with np.testing.assert_raises(ValueError):
    cx.Adam(lr, epsilon=1e-100)
decay = cx.AdamW(lr, weight_decay=1e20)
weight = cx.Tensor.ones([1])
zeros = {"weight": cx.Tensor.zeros([1])}
decay.set_learning_rate(1e20)
with np.testing.assert_raises(ValueError):
    decay.step({"weight": weight}, zeros)
np.testing.assert_array_equal(weight.to_numpy(), [1.0])
decay.set_learning_rate(1e-21)
decay.step({"weight": weight}, zeros)
np.testing.assert_allclose(weight.to_numpy(), [0.9], atol=1e-6)
assert device.is_active()
print("PASS Float32 boundaries and recovery after scheduled AdamW overflow")

for name in ("Adadelta", "LAMB", "Lion", "Adamax", "RAdam", "Adafactor", "Muon", "ASGD", "Rprop", "LARS"):
    path = cx.optimize.follow("x^2 + y^2", [1.0, -2.0], name, lr=0.01, steps=2)
    assert len(path["values"]) == 3 and path["values"][-1] < path["values"][0], name
print("PASS optimizer paths on a two-variable formula")


# These inputs and their mathematical first updates fit Float32. A naive
# intermediate (squared norm, lr*m, or lr/(1-beta1)) does not.
def check_large_inputs():
    def first_step(kind, rate, start, grad, expected, **options):
        p = cx.Tensor.from_numpy(np.array(start, np.float32))
        g = cx.Tensor.from_numpy(np.array(grad, np.float32))
        if kind == "LAMB":
            optimizer = cx.LAMB(rate, 0.9, 0.999, 1e-6, 0.0)
        else:
            optimizer = cx.DenseOptimizer(getattr(cx.OptimizerType, kind), rate, options)
        optimizer.step({"w": p}, {"w": g})
        actual = p.to_numpy()
        print(kind, "large input step", actual.tolist(), flush=True)
        np.testing.assert_allclose(actual, expected, rtol=3e-6, atol=1e-7, err_msg=kind)

    first_step("Adamax", 2, [0], [2e38], [-2], beta1=0.5)
    first_step("Adamax", 1e34, [0], [0], [0], beta1=0.999999)
    first_step("LARS", 1, [1], [2e19], [0.9], trust_coefficient=0.1)
    first_step("LARS", 1, [2e19], [1], [1.8e19], trust_coefficient=0.1)
    first_step("LAMB", 0.1, [2e19], [1], [1.8e19])
    first_step("Adafactor", 0.1, [2e19], [1], [1.8e19])
    # One Newton-Schulz iteration on a unit row has a closed form.
    # For either orientation the smaller Gram matrix is 1x1. This exercises
    # OpenCL's one-column result handling, including the 1x1 parameter.
    unit = -(3.4445 - 4.775 + 2.0315)
    first_step("Muon", 1, [[0, 0]], [[1e22, 0]], [[unit, 0]], ns_steps=1)
    first_step("Muon", 1, [[0], [0]], [[1e22], [0]], [[unit * 2**0.5], [0]], ns_steps=1)
    first_step("Muon", 1, [[0]], [[1e22]], [[unit]], ns_steps=1)

    with np.testing.assert_raises(ValueError):
        cx.DenseOptimizer(cx.OptimizerType.ASGD, 1e20, {"lambd": 1e20})
    opt = cx.DenseOptimizer(cx.OptimizerType.ASGD, 1e-21, {"lambd": 1e20})
    p = cx.Tensor.ones([1])
    opt.set_learning_rate(1e20)
    with np.testing.assert_raises(ValueError):
        opt.step({"w": p}, {"w": cx.Tensor.zeros([1])})
    np.testing.assert_array_equal(p.to_numpy(), [1.0])
    opt.set_learning_rate(1e-21)
    opt.step({"w": p}, {"w": cx.Tensor.zeros([1])})
    np.testing.assert_allclose(p.to_numpy(), [0.9], atol=1e-6)
    assert device.is_active()
    print("PASS large finite updates and recovery after ASGD overflow")


check_large_inputs()
