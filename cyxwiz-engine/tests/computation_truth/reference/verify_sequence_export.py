"""Run generated sequence and speaker models against packed PyTorch on CPU or CUDA.

Use --runtime <build>/bin/Release, --backend cpu or cuda, and --dll-dir for
each required DLL folder. Only run the output of a trusted local build.
"""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile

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
from verify_speaker_code_export import exported
import numpy as np
import torch
import pycyxwiz as cx

torch.set_num_threads(1)
exe = "test_code_export.exe" if os.name == "nt" else "test_code_export"
device = cx.Device(getattr(cx.DeviceType, args.backend.upper()), 0)
result = device.activate_exact(True)
if not (result.success and result.execution_validated and device.is_active()):
    raise RuntimeError(result.message)
print("Validated device", device.get_type(), device.get_info().name)

dump = subprocess.check_output([runtime / exe, "--dump-sequence"], text=True, stderr=subprocess.STDOUT)
torch.manual_seed(60)
lengths = [5, 2, 3]
mask = np.arange(5)[None, :] >= np.asarray(lengths)[:, None]
values = np.random.default_rng(60).normal(size=(3, 5, 3)).astype(np.float32)
values[mask] = 1000
tensor = cx.Tensor.from_numpy


def oracle(model, kind, speaker):
    # Load the same weights in both frameworks. Reference layers for speaker
    # recognition have their own independent numerical fixtures.
    cell = getattr(torch.nn, kind.upper())(3, 4 if speaker else 5, batch_first=True, bidirectional=True)
    x = torch.tensor(values, requires_grad=True)
    packed = torch.nn.utils.rnn.pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
    sequence, hidden = cell(packed)
    params = {}
    for direction, suffix in (("forward", ""), ("reverse", "_reverse")):
        for name, key in (("weight_ih", "W_ih"), ("weight_hh", "W_hh"), ("bias_ih", "b_ih"), ("bias_hh", "b_hh")):
            params[f"layer0.layer0.{direction}.{key}"] = getattr(cell, name + "_l0" + suffix)
    if speaker:
        steps, _ = torch.nn.utils.rnn.pad_packed_sequence(sequence, batch_first=True)
        pool = exported("AttentivePool")(attention_size=5, context=True)
        head = exported("CosineDense")(classes=3, scale=7)
        scores = head(pool(steps, torch.tensor(lengths)))
        params.update({"layer1." + k: v for k, v in pool.named_parameters()})
        params["layer2.weight"] = head.weight
        targets = torch.tensor([0, 1, 2])
        loss = exported("AngularMarginLoss")(scale=7, margin=0.125)(scores, targets)
    else:
        if kind == "lstm":
            hidden = hidden[0]
        head = torch.nn.Linear(10, 1)
        scores = head(torch.cat([hidden[-2], hidden[-1]], dim=1))
        params.update({"layer1." + k: v for k, v in head.named_parameters()})
        targets = torch.tensor([[0.5], [-0.25], [1.0]])
        loss = torch.nn.functional.mse_loss(scores, targets)
    loss.backward()
    native = model.network.get_parameters()
    assert native.keys() == params.keys(), (list(native), list(params))
    model.network.set_parameters({k: tensor(v.detach().numpy().reshape(native[k].shape())) for k, v in params.items()})
    return x, scores.detach().numpy(), targets.numpy(), loss.item(), params


def check(kind, speaker):
    name = kind if speaker else kind + "_last"
    src = dump.split("BEGIN " + name + "\n", 1)[1].split("\nEND " + name, 1)[0]
    scope = {"__name__": "generated"}
    exec(compile(src, name, "exec"), scope)
    model = scope["GeneratedModel"]()
    x, expected, targets, loss, params = oracle(model, kind, speaker)
    inputs = tensor(values)
    y = tensor(targets.astype(np.int32) if speaker else targets)
    for bad in ([1], [5, 0, 1], [6, 2, 3], [-1, 3, 4]):
        with np.testing.assert_raises(ValueError):
            model.predict(inputs, bad)
    result = model.predict(inputs, lengths).to_numpy()
    np.testing.assert_allclose(result, expected, atol=3e-5, rtol=3e-5)
    changed = values.copy()
    changed[mask] = -9000
    np.testing.assert_allclose(model.predict(tensor(changed), lengths).to_numpy(), result, atol=1e-6)
    output = model.forward(inputs, training=True, lengths=lengths)
    if speaker:
        model.loss.margin = 0.125
    dx = model.network.backward(model.loss.backward(output, y)).to_numpy()
    np.testing.assert_array_equal(dx[mask], 0)
    np.testing.assert_allclose(dx, x.grad.numpy(), atol=4e-5, rtol=2e-4)
    value = model.train_batch(tensor(changed), y, lengths, epoch=2)
    np.testing.assert_allclose(value.to_numpy().item(), loss, atol=3e-5, rtol=3e-5)
    grads = model.network.get_gradients()
    assert grads.keys() == params.keys()
    for key, param in params.items():
        actual = grads[key].to_numpy().reshape(param.shape)
        np.testing.assert_allclose(actual, param.grad.numpy(), atol=5e-5, rtol=2e-4, err_msg=name + " " + key)
    after = model.predict(inputs, lengths).to_numpy()
    assert np.isfinite(after).all() and not np.array_equal(after, result)
    if speaker:
        assert model.loss.margin == 0.125
        model.train(lambda epoch: [(inputs, y, lengths)], epochs=3)
        assert model.loss.margin == 0.25
    # An ordinary full batch after a padded one must consume every frame.
    np.testing.assert_allclose(model.predict(inputs).to_numpy(), model.predict(inputs, [5] * 3).to_numpy(), atol=2e-5)
    # The inference file contains weights. Rebuild the graph before loading them.
    with tempfile.TemporaryDirectory() as temp:
        path = str(Path(temp) / "sequence.cyxmodel")
        reference = model.predict(inputs, lengths).to_numpy()
        assert model.network.save(path)
        restored = scope["GeneratedModel"]()
        assert restored.network.load(path)
        np.testing.assert_allclose(restored.predict(inputs, lengths).to_numpy(), reference, atol=1e-6, rtol=1e-6)
    assert device.is_active()
    print(name, "max score error", np.max(abs(result - expected)), "input gradient error",
          np.max(abs(dx - x.grad.numpy())), len(grads), "parameter gradients passed", flush=True)


for cell in ("rnn", "gru", "lstm"):
    for speaker_head in (False, True):
        check(cell, speaker_head)
print("PASS")
