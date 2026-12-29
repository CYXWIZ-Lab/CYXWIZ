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
