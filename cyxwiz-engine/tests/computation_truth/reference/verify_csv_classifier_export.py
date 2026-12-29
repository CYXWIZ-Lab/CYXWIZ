"""Exercise CSV training and inference from test_code_export and test_normalize_from_training.

Run with --runtime <build>/bin/Release, --backend BACKEND, --device N and --dll-dir for
each dependency. Install TensorFlow to also run TensorFlow and Keras.
"""
import argparse
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch
from arrayfire_test_device import activate_device, add_device_arguments

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--runtime", required=True, type=Path)
add_device_arguments(parser)
parser.add_argument("--dll-dir", action="append", type=Path, default=[])
args = parser.parse_args()
runtime = args.runtime.resolve()
dirs = [str(p.resolve()) for p in [runtime, *args.dll_dir]]
os.environ["PATH"] = os.pathsep.join([*dirs, os.environ["PATH"]])
os.environ["AF_BACKEND"] = args.backend
os.environ.pop("CYXWIZ_DEVICE_INDEX", None)  # The parent selects --device through the SDK.
# Use the shared switch for the exporter and fresh interpreters as well.
sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "cyxwiz-backend/python/tests"))
from pycyxwiz_test_env import apply_test_device_switch

os.environ["CYXWIZ_TEST_ARRAYFIRE_BACKEND"] = args.backend
os.environ[f"CYXWIZ_{args.backend.upper()}_TEST_DEVICE"] = str(args.device)
apply_test_device_switch()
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
device = activate_device(cx, args)


def check_sdk_regression():
    # Include zero, exact knees, both signs, and a nonsquare layout.
    values = np.array([[-2, -0.375, -0.125, 0], [0.125, 0.375, 1, 4]], dtype=np.float32)
    zeros = np.zeros_like(values)
    pred, target = cx.Tensor.from_numpy(values), cx.Tensor.from_numpy(zeros)
    cases = [(cx.MSELoss, torch.nn.MSELoss, {}), (cx.L1Loss, torch.nn.L1Loss, {}),
             (cx.SmoothL1Loss, torch.nn.SmoothL1Loss, {"beta": 0.375}),
             (cx.SmoothL1Loss, torch.nn.SmoothL1Loss, {"beta": 0.0}),
             (cx.HuberLoss, torch.nn.HuberLoss, {"delta": 0.375})]
    for make, reference, options in cases:
        for reduction in ("mean", "sum", "none"):
            loss = make(reduction=getattr(cx.Reduction, reduction.title()), **options)
            t = torch.tensor(values, requires_grad=True)
            expected = reference(reduction=reduction, **options)(t, torch.from_numpy(zeros))
            expected.sum().backward()
            result = loss.forward(pred, target).to_numpy()
            np.testing.assert_allclose(result, expected.detach().numpy(), atol=1e-6, rtol=1e-6)
            np.testing.assert_allclose(loss.backward(pred, target).to_numpy(), t.grad.numpy(), atol=1e-6, rtol=1e-6)
    for invalid in (-1, float("inf"), float("nan")):
        for make in (cx.SmoothL1Loss, cx.HuberLoss):
            with np.testing.assert_raises(ValueError):
                make(invalid)
    with np.testing.assert_raises(ValueError):
        cx.HuberLoss(0)
    print("SDK regression losses: 15 PyTorch forward and backward comparisons passed", args.backend)


check_sdk_regression()


def compile_models(dump):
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
    return scripts


scripts = compile_models(dump)


def native_rows(key):
    return [int(i) for i in dump.split(key + " ", 1)[1].splitlines()[0].split()]


def round_trip(api, trained, path, x, columns, *, normalized):
    # No training input, optimizer, or graph-specific global fit is available on reload.
    load = api["load_inference"]
    model = load(path)
    assert model.columns == tuple(columns)
    reference = api["predict"](trained, x)
    np.testing.assert_allclose(model.predict(x, columns), reference, atol=1e-6)
    np.testing.assert_allclose(model.predict(x[::-1], columns), reference[::-1], atol=1e-6)
    with np.testing.assert_raises(ValueError):
        model.predict(x, columns[::-1])
    with np.testing.assert_raises(ValueError):
        model.predict(x[:, :1])
    with np.testing.assert_raises(FileExistsError):
        model.save(path)
    if normalized:
        for actual, expected in zip(model.stats, trained.stats):
            np.testing.assert_array_equal(actual, expected)
    else:
        assert model.stats is None
    with np.load(path, allow_pickle=False) as saved:
        arrays = dict(saved)
    bad = path.with_suffix(".bad.npz")
    key = next(k for k in arrays if k not in ("contract", "columns", "mean", "std"))
    for change in ({"contract": "other"}, {"columns": ["duplicate"] * 2},
                   {"std": np.zeros(2, np.float32)}, {key: np.zeros((1, 9), np.float32)},
                   {key: np.full_like(arrays[key], np.nan)}, {key: arrays[key].astype(np.float64)}):
        np.savez(bad, **{**arrays, **change})
        with np.testing.assert_raises(ValueError):
            load(bad)
    del arrays[key]
    np.savez(bad, **arrays)
    with np.testing.assert_raises(ValueError):
        load(bad)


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
        archive = path.with_suffix(f".{name}.npz")
        trained = api["train_csv"](path, save_to=archive)
    finally:
        api.update(train_batch=step, predict=predict)
    assert len(seen) == len(expected)
    for actual, wanted in zip(seen, expected):
        np.testing.assert_array_equal(actual, wanted)
    np.testing.assert_array_equal(evaluated, np.concatenate([np.flatnonzero(parts == p) for p in (1, 1, 2)]))
    first = predict(trained, x)
    assert first.shape == (13, 2) and np.isfinite(first).all()
    np.testing.assert_allclose(predict(trained, x), first, atol=1e-6)
    round_trip(api, trained, archive, x, ["id", "value"], normalized=False)
    print(name, "passed native split, epoch order, 6 updates, validation, held-out test and inference reload")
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
for value in ("-1", "1x", " 1", "2147483648"):
    with patch.dict(os.environ, CYXWIZ_DEVICE_INDEX=value), np.testing.assert_raises(ValueError):
        pc["_prepare_device"]()
with patch.dict(os.environ, AF_BACKEND="", CYXWIZ_DEVICE_INDEX="0"), np.testing.assert_raises(ValueError):
    pc["_prepare_device"]()
with patch.dict(os.environ, CYXWIZ_DEVICE_INDEX="99999"), np.testing.assert_raises(RuntimeError):
    pc["_prepare_device"]()
assert device.is_active()
print("Generated device selection rejected invalid, ambiguous and unavailable indices")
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


arrow = subprocess.check_output([runtime / exe.replace("code_export", "normalize_from_training"),
                                 "--dump-export-fit"], text=True, stderr=subprocess.STDOUT)


def arrow_values(key):
    return np.fromstring(arrow.split(key + " ", 1)[1].splitlines()[0], dtype=np.float32, sep=" ")


def check_fresh_cx(dump, path):
    # A parent test that activates a device before exec() masks startup faults
    # in the standalone script. Each subprocess imports the SDK from scratch.
    source = dump.split("BEGIN cx\n", 1)[1].split("\nEND cx", 1)[0]
    script = path.with_name("generated.py")
    script.write_text(source, encoding="utf-8")
    bootstrap = f"""
import os, runpy, sys
expected_index = {args.device}
os.environ["CYXWIZ_DEVICE_INDEX"] = str(expected_index)
if os.name == "nt":
    handles = [os.add_dll_directory(d) for d in sys.argv[1:]]
sys.path.insert(0, sys.argv[1])
"""
    for program in ("""
sys.argv = ["generated.py", "regression.csv", "--save-inference", "model.fit"]
trained = runpy.run_path("generated.py", run_name="__main__")["trained_model"]
import numpy as np
np.save("reference.npy", trained.predict([[1, 7], [2, 7]]))
""", """
api = runpy.run_path("generated.py", run_name="verify")
model = api["load_inference"]("model.fit")
import numpy as np
np.testing.assert_allclose(model.predict([[1, 7], [2, 7]], ["feature", "constant"]),
                           np.load("reference.npy"), rtol=1e-6, atol=1e-6)
""", """
# Model the Script Editor's shared __main__ after another script used argv.
import pycyxwiz as cx
selected = cx.Device(getattr(cx.DeviceType, os.environ["AF_BACKEND"].upper()), expected_index)
assert selected.activate_exact(True).success and selected.is_active()
sys.cyxwiz_engine = True
os.environ["CYXWIZ_DEVICE_INDEX"] = "99999"  # Studio owns the device selection.
sys.argv = ["previous.py", "missing.csv", "--save-inference", "unrelated.fit"]
trained = runpy.run_path("generated.py", run_name="__main__")["trained_model"]
assert trained.columns == ("feature", "constant")
assert not os.path.exists("unrelated.fit")
assert selected.is_active()
print("cx ignored stale argv in the Studio namespace")
"""):
        # Verify both fresh standalone processes and the bound Studio run.
        verify = """
import pycyxwiz as cx
device = cx.Device.get_current_device()
assert device.is_active() and device.get_type() == getattr(cx.DeviceType, os.environ["AF_BACKEND"].upper())
assert device.get_device_id() == expected_index, (device.get_device_id(), expected_index)
print("Studio" if getattr(sys, "cyxwiz_engine", False) else "Standalone",
      device.get_type(), device.get_device_id(), device.get_info().name)
"""
        subprocess.run([sys.executable, "-X", "faulthandler", "-c", bootstrap + program + verify, *dirs],
                       cwd=path.parent, check=True, timeout=180)
    print("cx passed standalone training and inference reload", args.backend)


def exercise_regression(api, path):
    x, y, parts, names = api["load_csv"](path, include_names=True)
    assert names == ("feature", "constant")
    np.testing.assert_array_equal(x[:, 0], np.arange(31))
    np.testing.assert_array_equal(x[:, 1], 7)
    assert dict(api["CONFIG"]["excluded"]) == {"batch": "group", "id": "id", "notes": "ignore", "w": "weight"}
    np.testing.assert_array_equal(parts, native_rows("PARTITIONS"))
    assert y.dtype == np.float32 and y.shape == (31, 1)
    np.testing.assert_array_equal(y[:, 0], (np.arange(31) % 9 - 4) * 0.25)
    for epoch in (1, 2):
        np.testing.assert_array_equal(np.concatenate(list(api["train_batches"](parts, epoch))),
                                      native_rows(f"EPOCH{epoch}"))
    np.testing.assert_array_equal(np.sort(arrow_values("TRAIN_ROWS")), np.flatnonzero(parts == 0))
    for mode, key in (("one", "POOLED"), ("column", "BY_COLUMN")):
        api["CONFIG"]["scale"] = mode
        mean, std = api["fit_normalize"](x, parts)
        np.testing.assert_allclose(((x - mean) / std).ravel(), arrow_values(key), atol=1e-6)
    raw = np.array([[0, 7], [4, 7], [12, 8]], np.float32)
    mean, std = api["fit_normalize"](raw, np.array([0, 0, 2]))
    np.testing.assert_array_equal(((raw - mean) / std).ravel(), native_rows("SCALED"))
    # One value pools columns. Typed values are independent of all rows.
    config = api["CONFIG"]
    config["scale"] = "one"
    pooled = api["fit_normalize"](raw, np.array([0, 0, 2]))
    np.testing.assert_allclose(pooled[0], raw[:2].mean())
    np.testing.assert_allclose(pooled[1], raw[:2].std())
    config.update(scale="fixed", mean="4", std="3")
    assert api["fit_normalize"](raw, np.array([0, 0, 2])) == (4, 3)
    config["scale"] = "column"

    # No validation or test value may affect the fitted transform.
    changed = x.copy()
    changed[parts != 0] = 1e8
    mean, std = api["fit_normalize"](x, parts)
    np.testing.assert_array_equal(api["fit_normalize"](changed, parts), (mean, std))
    np.testing.assert_allclose(mean, x[parts == 0].mean(axis=0, dtype=np.float64), atol=1e-6)
    np.testing.assert_allclose(std, [x[parts == 0, 0].std(dtype=np.float64), 1], atol=1e-6)
    trained = api["train_csv"](path)
    archive = path.with_suffix(f".{api['_FRAMEWORK']}.fit")
    trained.save(archive)
    round_trip(api, trained, archive, x, ["feature", "constant"], normalized=True)
    result = trained.predict(x, ["feature", "constant"])
    assert result.shape == y.shape and np.isfinite(result).all()
    np.testing.assert_allclose(result, api["predict"](trained.network, (x - mean) / std), atol=1e-6)
    np.testing.assert_allclose(result, api["predict"](trained, x), atol=1e-6)
    try:
        trained.predict(x, ["constant", "feature"])
    except ValueError:
        pass
    else:
        raise AssertionError("Reordered feature columns accepted")
    return (x - mean) / std, y


dump = subprocess.check_output([runtime / exe, "--dump-regression"], text=True, stderr=subprocess.STDOUT)
regressors = compile_models(dump)
with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / "regression.csv"
    # Quoted ignored text and text IDs need no numeric conversion. The Weight
    # must not become a feature or affect the fitted statistics.
    path.write_text("id,feature,class,batch,constant,w,notes\n" +
                    "".join(f'S{i},{i},{(i%9-4)*0.25},G{i%3},7,{i*1e6},"detail, {i}"\n' for i in range(31)))
    empty = path.with_name("no_features.csv")
    empty.write_text("id,class,notes\nabc,1,xyz\n")
    with np.testing.assert_raises_regex(ValueError, "No CSV features"):
        regressors["torch"]["load_csv"](empty)
    check_fresh_cx(dump, path)
    for name, api in regressors.items():
        x, y = exercise_regression(api, path)
        print(name, "passed MSE, Arrow fit, constant column, leakage and raw inference reload checks")

# Compare each generated regression loss, independent of random masking. With
# zero initial weights only the output bias receives a gradient on the first
# step. The expected loss and bias update come from a separate PyTorch oracle.
for objective, criterion in (("l1", torch.nn.L1Loss()), ("smooth_l1", torch.nn.SmoothL1Loss(beta=0.375)),
                             ("huber", torch.nn.HuberLoss(delta=0.375))):
    case = subprocess.check_output([runtime / exe, "--dump-" + objective], text=True, stderr=subprocess.STDOUT)
    inputs = np.zeros((5, 2), np.float32)
    targets = np.asarray([[-0.5], [-0.375], [0], [0.125], [1.75]], np.float32)
    bias = torch.zeros(1, requires_grad=True)
    optimizer = torch.optim.Adam([bias], lr=0.01)
    expected_loss = criterion(bias.expand(5, 1), torch.from_numpy(targets))
    expected_loss.backward()
    optimizer.step()
    for name, api in compile_models(case).items():
        assert api["OBJECTIVE"] == objective
        if objective != "l1":
            assert api["BETA"] == 0.375
        network, opt = api["make_model"](2)
        api["predict"](network, inputs)
        api["_restore"](network, {k: np.zeros_like(w) for k, w in api["_weights"](network).items()})
        actual_loss = api["train_batch"](network, opt, inputs, targets)
        np.testing.assert_allclose(actual_loss, expected_loss.item(), atol=2e-6)
        np.testing.assert_allclose(api["predict"](network, inputs), bias.item(), atol=2e-6)
        print(name, objective, "loss and first Adam update match PyTorch")

# An explicit same-weight, no-dropout reference makes a [B] vs [B,1] error visible.
tc, pc = regressors["torch"], regressors["cx"]
pt, _ = tc["make_model"](2)
pt.eval()
tc["predict"](pt, x)
pc["CONFIG"]["layers"][2][1] = "0"
native, adam = pc["make_model"](2)
params = dict(pt.named_parameters())
mapping = {k: k.replace("layer3.", "layer1.") for k in native.get_parameters()}
native.set_parameters({k: cx.Tensor.from_numpy(params[v].detach().numpy()) for k, v in mapping.items()})
reference = torch.optim.Adam(pt.parameters(), lr=0.01)
for _ in range(2):
    reference.zero_grad(set_to_none=True)
    loss = torch.nn.functional.mse_loss(pt(torch.from_numpy(x)), torch.from_numpy(y))
    loss.backward()
    reference.step()
    actual_loss = pc["train_batch"](native, adam, x, y)
    np.testing.assert_allclose(actual_loss, loss.item(), atol=2e-6, rtol=1e-5)
    actual = pc["predict"](native, x)
    expected = tc["predict"](pt, x)
    np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-5)
    print("MSE error", abs(actual_loss - loss.item()), "post-Adam max error", np.max(np.abs(actual - expected)))
assert device.is_active()

# A second optimizer recipe, including a non-default LR and momentum. Run
# the original training script first, then compare two deterministic updates.
dump = subprocess.check_output([runtime / exe, "--dump-sgd"], text=True, stderr=subprocess.STDOUT)
sgd = compile_models(dump)
with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / "sgd.csv"
    path.write_text("id,class,value\n" + "".join(f"{i},{i%2},{1-2*(i%2)}\n" for i in range(13)))
    for name, api in sgd.items():
        assert api["CONFIG"]["optimizer"] == "sgd"
        x, y = exercise(name, api, path)

tc = sgd["torch"]
pt, offered = tc["make_model"](2)
assert isinstance(offered, torch.optim.SGD)
group = offered.param_groups[0]
assert (group["lr"], group["momentum"], group["nesterov"]) == (0.025, 0.65, True)
tc["predict"](pt, x)
params = tc["_weights"](pt)
models = {}
for name, api in sgd.items():
    if name == "torch":
        continue
    if name == "cx":
        api["CONFIG"]["layers"][2][1] = "0"
    model, optimizer = api["make_model"](2)
    if name == "cx":
        weights = {k: params[k.replace("layer3.", "layer1.")] for k in model.get_parameters()}
    else:
        for layer in model.layers:
            if isinstance(layer, api["tf"].keras.layers.Dropout):
                layer.rate = 0.0
        api["predict"](model, x)
        weights = {f"w{i}": params[f"layer{i//2}." + ("bias" if i % 2 else "weight")].T for i in range(4)}
    api["_restore"](model, weights)
    np.testing.assert_allclose(api["predict"](model, x), tc["predict"](pt, x), atol=2e-6, rtol=1e-5)
    models[name] = model, optimizer

reference = torch.optim.SGD(pt.parameters(), lr=0.025, momentum=0.65, nesterov=True)
for step in (1, 2):
    reference.zero_grad(set_to_none=True)
    loss = torch.nn.functional.cross_entropy(pt(torch.from_numpy(x)), torch.from_numpy(y))
    loss.backward()
    reference.step()
    expected = tc["predict"](pt, x)
    for name, (model, optimizer) in models.items():
        actual_loss = sgd[name]["train_batch"](model, optimizer, x, y)
        np.testing.assert_allclose(actual_loss, loss.item(), atol=2e-6, rtol=1e-5)
        actual = sgd[name]["predict"](model, x)
        np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-5)
        print(name, "Nesterov SGD", step, "maximum output error", np.max(np.abs(actual - expected)))
assert device.is_active()
