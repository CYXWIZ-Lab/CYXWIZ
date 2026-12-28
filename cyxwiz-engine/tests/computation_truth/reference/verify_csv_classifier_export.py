"""Exercise the exact CSV classifier scripts emitted by a trusted test_code_export build.

Run with --runtime <build>/bin/Release --backend cpu or cuda and --dll-dir for
each dependency. Install TensorFlow to also run TensorFlow and Keras.
"""
import argparse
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
import importlib.util
import tempfile
import numpy as np
import torch
import pycyxwiz as cx

torch.set_num_threads(1)
exe = "test_code_export.exe" if os.name == "nt" else "test_code_export"
dump = subprocess.check_output([runtime / exe, "--dump-csv"], text=True, stderr=subprocess.STDOUT)
device = cx.Device(getattr(cx.DeviceType, args.backend.upper()), 0)
result = device.activate_exact(True)
if not (result.success and result.execution_validated and device.is_active()):
    raise RuntimeError(result.message)
print("Validated device", device.get_type(), device.get_info().name)
scripts = {}
for name in ("torch", "cx", "tf", "keras"):
    source = dump.split(f"BEGIN {name}\n", 1)[1].split(f"\nEND {name}", 1)[0]
    program = compile(source, f"<generated {name}>", "exec")
    if name in ("tf", "keras") and not importlib.util.find_spec("tensorflow"):
        print(name, "syntax only (TensorFlow unavailable)")
        continue
    scope = {"__name__": "generated"}
    exec(program, scope)
    scripts[name] = scope


def native_rows(key):
    return [int(i) for i in dump.split(key + " ", 1)[1].splitlines()[0].split()]


def exercise(name, api, path):
    x, y, parts = api["load_csv"](path)
    np.testing.assert_array_equal(parts, native_rows("PARTITIONS"))
    np.testing.assert_array_equal(y, np.arange(13) % 2)
    np.testing.assert_array_equal(x[:, 0], np.arange(13))
    np.testing.assert_array_equal(x[:, 1], 1 - 2*y)
    expected = []
    for epoch in (1, 2):
        batches = list(api["train_batches"](parts, epoch))
        np.testing.assert_array_equal(np.concatenate(batches), native_rows(f"EPOCH{epoch}"))
        assert [len(ix) for ix in batches] == [3, 3, 2]
        expected.extend(batches)
    api["CONFIG"]["drop_last"] = "true"
    assert [len(ix) for ix in api["train_batches"](parts, 1)] == [3, 3]
    api["CONFIG"]["drop_last"] = "false"

    seen, evaluated = [], []
    step, predict = api["train_batch"], api["predict"]

    def checked_step(model, optimizer, xb, yb):
        seen.append(xb[:, 0].copy())
        return step(model, optimizer, xb, yb)

    def checked_predict(model, xb):
        evaluated.extend(xb[:, 0])
        return predict(model, xb)

    api.update(train_batch=checked_step, predict=checked_predict)
    try:
        trained = api["train_csv"](path)
    finally:
        api.update(train_batch=step, predict=predict)
    assert len(seen) == len(expected)
    for actual, wanted in zip(seen, expected):
        np.testing.assert_array_equal(actual, wanted)
    np.testing.assert_array_equal(evaluated, np.concatenate([np.flatnonzero(parts == p) for p in (1, 1, 2)]))
    first = predict(trained, x)
    assert first.shape == (13, 2) and np.isfinite(first).all()
    np.testing.assert_allclose(predict(trained, x), first, atol=1e-6)
    print(name, "passed native split, epoch order, 6 updates, validation, held-out test and repeat inference")
    return x, y


with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / "two features.csv"
    path.write_text("id,class,value\n" + "".join(f"{i},{i%2},{1-2*(i%2)}\n" for i in range(13)))
    for name, api in scripts.items():
        x, y = exercise(name, api, path)
    for bad in ("id,value\n1,2", "id,class,value\n1,0", "id,class,value\n1,2,4",
                "id,class,value\nNaN,0,1", "id,class,value\n1,0.5,3", "id,class,value\n"):
        path.write_text(bad)
        try:
            scripts["torch"]["load_csv"](path)
        except ValueError:
            continue
        raise AssertionError(f"Accepted invalid CSV {bad!r}")

# Turn off random masking for a controlled, identical Adam update on each backend.
tc, pc = scripts["torch"], scripts["cx"]
torch.manual_seed(56)
pt, _ = tc["make_model"](2)
tc["predict"](pt, x)
pc["CONFIG"]["layers"][2][1] = "0"
native, adam = pc["make_model"](2)
params = dict(pt.named_parameters())
mapping = {k: k.replace("layer3.", "layer1.") for k in native.get_parameters()}
native.set_parameters({k: cx.Tensor.from_numpy(params[v].detach().numpy()) for k, v in mapping.items()})
before = tc["predict"](pt, x)
np.testing.assert_allclose(pc["predict"](native, x), before, rtol=1e-5, atol=2e-6)
# Independent PyTorch reference with dropout disabled and the canvas Adam settings.
pt.eval()
reference = torch.optim.Adam(pt.parameters(), lr=0.01)
reference.zero_grad(set_to_none=True)
ce = torch.nn.functional.cross_entropy(pt(torch.from_numpy(x)), torch.from_numpy(y))
ce.backward()
reference.step()
loss = ce.item()
actual_loss = pc["train_batch"](native, adam, x, y)
np.testing.assert_allclose(actual_loss, loss, rtol=1e-5, atol=2e-6)
after = tc["predict"](pt, x)
assert not np.array_equal(after, before)
actual = pc["predict"](native, x)
np.testing.assert_allclose(actual, after, atol=1e-5, rtol=1e-5)
for k, value in native.get_parameters().items():
    np.testing.assert_allclose(value.to_numpy(), params[mapping[k]].detach().numpy(), atol=2e-6, rtol=1e-5)
assert device.is_active()
print("Cross entropy error", abs(actual_loss - loss), "post-Adam maximum logit error", np.max(np.abs(actual-after)))
