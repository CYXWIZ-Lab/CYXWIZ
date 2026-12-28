"""Compare the fixed graph emitted by test_code_export --dump-softmax to PyTorch.

Run with --runtime <build>/bin/Release --backend cpu (or cuda). Add --dll-dir
for each dependency directory on Windows. Only run a trusted local build.
"""
import argparse
import importlib.util
import os
from pathlib import Path
import subprocess
import sys

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--runtime", required=True, type=Path)
parser.add_argument("--backend", choices=("cpu", "cuda"), default="cpu")
parser.add_argument("--dll-dir", action="append", type=Path, default=[])
args = parser.parse_args()
runtime = args.runtime.resolve()
dirs = [str(p.resolve()) for p in [runtime, *args.dll_dir]]
os.environ["PATH"] = os.pathsep.join([*dirs, os.environ["PATH"]])
os.environ["AF_BACKEND"] = args.backend
if os.name == "nt":
    handles = [os.add_dll_directory(p) for p in dirs]
sys.path.insert(0, str(runtime))
exe = "test_code_export.exe" if os.name == "nt" else "test_code_export"
# The child only serializes source. Device selection below controls the numerical test.
dump = subprocess.check_output([runtime / exe, "--dump-softmax"], text=True, stderr=subprocess.STDOUT)
programs = {}
for target in ("torch", "cx", "tf", "keras"):
    source = dump.split(f"BEGIN {target}\n", 1)[1].split(f"\nEND {target}", 1)[0]
    programs[target] = compile(source, f"<generated {target}>", "exec")

import numpy as np
import torch
import pycyxwiz as cx

torch.set_num_threads(1)
device = cx.Device(getattr(cx.DeviceType, args.backend.upper()), 0)
activation = device.activate_exact(True)
if not (activation.success and activation.execution_validated and device.is_active()):
    raise RuntimeError(activation.message)
print("Validated device", device.get_type(), device.get_device_id(), device.get_info().name)


def model(target):
    scope = {"__name__": "generated"}
    exec(programs[target], scope)
    return scope["model"] if target == "keras" else scope["GeneratedModel"]()


# The C++ export test checks the mode passed by the MLP. Also exercise
# the binding with exactly the inference arguments the script now uses.
ones = np.ones((2, 32), dtype=np.float32)
inference = cx.dropout(cx.Tensor.from_numpy(ones), p=0.25, training=False)
np.testing.assert_array_equal(inference.to_numpy(), ones)
print("PyCyxWiz dropout inference preserved the input")

tf_targets = ()
if importlib.util.find_spec("tensorflow") is not None:
    import tensorflow as tf
    tf_targets = ("tf", "keras")
else:
    print("TensorFlow and Keras syntax only (TensorFlow unavailable)")

native = model("cx")
exported = model("torch").eval()
rng = np.random.default_rng(55)
print("Compiled all four targets. Running PyTorch", torch.__version__, "and PyCyxWiz", args.backend)
for shape in [(2, 4), (2, 3, 4), (1, 2, 3, 5), (2, 3, 1)]:
    values = rng.normal(size=shape).astype(np.float32)
    values[0] += 1000.0
    x = torch.tensor(values, requires_grad=True)
    ref = torch.softmax(x, dim=-1)
    actual = exported(x)
    torch.testing.assert_close(actual, ref)
    dy = torch.tensor(rng.normal(size=shape), dtype=x.dtype)
    gradient = torch.autograd.grad(ref, x, dy)[0]
    torch.testing.assert_close(torch.autograd.grad(actual, x, dy)[0], gradient)
    for target in tf_targets:
        # A Keras Sequential model infers its input rank on first call.
        network = model(target)
        tensor = tf.convert_to_tensor(values)
        with tf.GradientTape() as tape:
            tape.watch(tensor)
            result = network(tensor, training=False)
        grad = tape.gradient(result, tensor, output_gradients=tf.convert_to_tensor(dy.numpy()))
        np.testing.assert_allclose(result.numpy(), ref.detach().numpy(), atol=1e-6, rtol=1e-5)
        np.testing.assert_allclose(grad.numpy(), gradient.numpy(), atol=1e-6, rtol=1e-5)
        print(target, shape, "forward and input gradient match PyTorch")
    output = native.forward(cx.Tensor.from_numpy(values)).to_numpy()
    if not device.is_active():
        raise RuntimeError("Device changed during generated forward")
    expected = ref.detach().numpy()
    np.testing.assert_allclose(output, expected, atol=1e-6, rtol=1e-5)
    np.testing.assert_allclose(output.sum(axis=-1), 1.0, atol=1e-6)
    print(shape, "max absolute error", float(np.max(np.abs(output - expected))))
