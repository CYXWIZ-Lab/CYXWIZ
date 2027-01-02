"""Run the two Task 51 PyCyxWiz exports against an independent CPU PyTorch model.

Pass --runtime <build>/bin/Release and one --dll-dir per dependency folder.
By default test_code_export emits both scripts. Alternatively supply its trusted
--dump-bert-sequence and --dump-bert-token outputs via --sequence and --token.
No external corpus or model downloads are needed.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile

from arrayfire_test_device import activate_device, add_device_arguments

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--runtime", required=True, type=Path)
parser.add_argument("--dll-dir", action="append", default=[], type=Path)
parser.add_argument("--sequence", type=Path)
parser.add_argument("--token", type=Path)
parser.add_argument("--output", type=Path, help="Optional JSON report")
add_device_arguments(parser)
args = parser.parse_args()
if bool(args.sequence) != bool(args.token):
    parser.error("Supply both generated files or neither")

runtime = args.runtime.resolve()
dirs = [str(d.resolve()) for d in [runtime, *args.dll_dir]]
os.environ["PATH"] = os.pathsep.join([*dirs, os.environ["PATH"]])
os.environ["AF_BACKEND"] = args.backend
os.environ["CYXWIZ_DEVICE_INDEX"] = str(args.device)
if os.name == "nt":
    handles = [os.add_dll_directory(d) for d in dirs]
sys.path.insert(0, str(runtime))

import numpy as np
import pycyxwiz as cx
import torch
from torch import nn

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
sdk = Path(cx.__file__).resolve()
if sdk.parent != runtime:
    raise RuntimeError(f"Expected the built PyCyxWiz extension in {runtime}, loaded {sdk}")
device = activate_device(cx, args)
tensor = cx.Tensor.from_numpy
tolerances = {"values": (3e-5, 2e-4), "adam": (2e-6, 2e-5)}


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def generated(kind, folder):
    path = getattr(args, kind)
    if path is None:
        executable = runtime / ("test_code_export.exe" if os.name == "nt" else "test_code_export")
        path = folder / (kind + ".py")
        # Rendering needs no GPU. Only the generated file should select the requested device.
        path.write_bytes(subprocess.check_output(
            [executable, "--dump-bert-" + kind], stdin=subprocess.DEVNULL,
            env=dict(os.environ, CYXWIZ_TEST_ARRAYFIRE_BACKEND="cpu"),
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0))
    scope = runpy.run_path(str(path), run_name="__main__")
    return scope["GeneratedModel"], digest(path)


class Reference(nn.Module):
    """Task 51 defaults, independent of the code generator's CONFIG."""
    def __init__(self, token):
        super().__init__()
        self.token = token
        self.embedding = nn.Embedding(128, 32, padding_idx=0)
        self.encoder = nn.TransformerEncoderLayer(32, 4, 64, dropout=0, batch_first=True,
                                                  activation="relu", norm_first=False)
        self.head = nn.Linear(32, 5 if token else 2)
        positions = torch.arange(8, dtype=torch.float64)[:, None]
        angles = positions / (10000.0 ** (torch.arange(0, 32, 2, dtype=torch.float64) / 32))
        self.positions = torch.stack((angles.sin(), angles.cos()), dim=-1).flatten(1).float()

    def forward(self, ids, mask):
        x = self.embedding(torch.from_numpy(ids)) + self.positions
        encoded = self.encoder(x, src_key_padding_mask=mask)
        return self.head(encoded if self.token else encoded[:, 0])

    def native(self, gradients=False):
        # Split the packed PyTorch projections only after autograd has populated the leaves.
        def view(p):
            return p.grad if gradients else p.detach()

        head = "layer3." if self.token else "layer5."
        result = {"layer0.weight": view(self.embedding.weight),
                  head + "weight": view(self.head.weight), head + "bias": view(self.head.bias)}
        attn = self.encoder.self_attn
        for name, key in (("weight", "W"), ("bias", "b")):
            prefix = "layer2.self_attn." + key + "_"
            packed = view(getattr(attn, "in_proj_" + name))
            result.update({prefix + k: t for k, t in zip("qkv", packed.chunk(3))})
            result[prefix + "o"] = view(getattr(attn.out_proj, name))
        for i in (1, 2):
            linear = getattr(self.encoder, f"linear{i}")
            norm = getattr(self.encoder, f"norm{i}")
            result[f"layer2.linear{i}.weights"] = view(linear.weight)
            result[f"layer2.linear{i}.bias"] = view(linear.bias)
            result[f"layer2.norm{i}.gamma"] = view(norm.weight)
            result[f"layer2.norm{i}.beta"] = view(norm.bias)
        return result


def verify(kind, folder):
    torch.manual_seed(51)
    token = kind == "token"
    model_type, source_hash = generated(kind, folder)
    model = model_type()
    reference = Reference(token)
    optimizer = torch.optim.Adam(reference.parameters(), lr=0.001)
    weights = reference.native()
    assert len(weights) == 19 and model.network.get_trainable_parameters().keys() == weights.keys()
    model.network.set_parameters({k: tensor(v.numpy().copy()) for k, v in weights.items()})
    assert device.is_active()
    errors = {}

    def compare(name, actual, expected, group="values"):
        actual = torch.from_numpy(actual.to_numpy().copy())
        atol, rtol = tolerances[group]
        torch.testing.assert_close(actual, expected.detach(), atol=atol, rtol=rtol,
                                   msg=lambda msg: f"{kind} {name}: {msg}")
        errors[name] = max(errors.get(name, 0), (actual - expected.detach()).abs().max().item())
        return actual

    ids = np.array([[1, 7, 7, 0, 0, 0, 0, 0], [3, 0, 0, 0, 0, 0, 0, 0],
                    [4, 5, 6, 3, 10, 9, 11, 8]], dtype=np.int32)
    lengths = [3, 1, 8]
    mask = torch.arange(8) >= torch.tensor(lengths)[:, None]
    changed = ids.copy()
    changed[mask.numpy()] = 127
    labels = np.arange(ids.size, dtype=np.int32).reshape(ids.shape) % 5
    labels[2, 1] = -100  # ignored class inside a real prefix
    if not token:
        labels = np.array([0, 1, 1], dtype=np.int32)

    x = tensor(ids)
    logits = reference(ids, mask)
    expected = torch.tensor(labels, dtype=torch.long)
    if token:
        expected[mask] = -100
    loss = nn.functional.cross_entropy(logits.flatten(0, -2), expected.flatten())
    logits.retain_grad()
    loss.backward()
    compare("forward", model.forward(x, training=True), logits)
    dy = tensor(logits.grad.numpy())
    model.backward(dy)
    grads = model.network.get_gradients()
    assert grads.keys() == weights.keys()
    for key, grad in reference.native(gradients=True).items():
        compare("backward/" + key, grads[key], grad)
    # Integer IDs have no derivative. The padding row in the embedding gradient must be exactly zero.
    np.testing.assert_array_equal(grads["layer0.weight"].to_numpy()[0], 0)
    with np.testing.assert_raises(RuntimeError):
        model.backward(dy)
    model.forward(x, training=True)
    with np.testing.assert_raises((ValueError, RuntimeError)):
        model.forward(tensor(ids[:, :-1]), training=True)
    with np.testing.assert_raises(RuntimeError):
        model.backward(dy)
    for invalid in ([3], [3, 0, 8], [3, 1, 9], [np.float32(2.5), 1, 8]):
        with np.testing.assert_raises((ValueError, RuntimeError)):
            model.predict(x, invalid)
    for invalid in (-1, 128):
        bad_ids = ids.copy()
        bad_ids[0, 0] = invalid
        with np.testing.assert_raises((ValueError, RuntimeError, IndexError)):
            model.predict(tensor(bad_ids))
    with np.testing.assert_raises((ValueError, RuntimeError)):
        model.train_batch(x, tensor(labels[:, None]))

    # Compare implicit padding, explicit lengths over nonzero tails and a full
    # singleton batch. Each update starts from the preceding Adam state.
    perturbed = labels.copy()
    if token:
        perturbed[mask.numpy()] = (perturbed[mask.numpy()] + 1) % 5
    batches = [(ids, labels, None, mask), (changed, perturbed, np.asarray(lengths, dtype=np.int32), mask),
               (ids[-1:], labels[-1:], None, mask[-1:])]
    for step, (values, classes, supplied, padded) in enumerate(batches):
        optimizer.zero_grad(set_to_none=True)
        scores = reference(values, padded)
        targets = torch.tensor(classes, dtype=torch.long)
        if token:
            targets[padded] = -100
        expected_loss = nn.functional.cross_entropy(scores.flatten(0, -2), targets.flatten())
        expected_loss.backward()
        inputs, targets = tensor(values), tensor(classes)
        if step == 2:
            model.train(lambda epoch: [(inputs, targets, supplied)], epochs=1)
        else:
            observed_loss = model.train_batch(inputs, targets, supplied)
            compare("loss", observed_loss, expected_loss.view(1))
        grads = model.network.get_gradients()
        assert grads.keys() == weights.keys()
        for key, expected_grad in reference.native(gradients=True).items():
            actual = compare("train/" + key, grads[key], expected_grad)
            # Adam magnifies near-zero gradient noise (especially the key bias,
            # invariant to shifts). Check its moments on identical encoder gradients
            # after testing them independently. The head remains fully end-to-end.
            if key.startswith(("layer0.", "layer2.")):
                expected_grad.copy_(actual)
        np.testing.assert_array_equal(grads["layer0.weight"].to_numpy()[[0, 127]], 0)
        optimizer.step()
        updated = model.network.get_parameters()
        assert updated.keys() == weights.keys()
        for key, value in reference.native().items():
            compare("adam/" + key, updated[key], value, group="adam")
        compare("prediction", model.predict(inputs, supplied), reference(values, padded))
        assert device.is_active()

    empty = np.zeros((1, 8), dtype=np.int32)
    compare("empty", model.predict(tensor(empty)), reference(empty, torch.arange(8)[None, :] >= 1))
    checkpoint = str(folder / (kind + ".cyxmodel"))
    if not model.network.save(checkpoint):
        raise RuntimeError(f"Failed to save {kind}")
    restored = model_type()
    if not restored.network.load(checkpoint):
        raise RuntimeError(f"Failed to reload {kind}")
    compare("reload", restored.predict(x), reference(ids, mask))
    assert device.is_active()
    print(kind, "passed", len(weights), "parameter gradients,", len(batches), "Adam steps, max error",
          max(errors.values()), flush=True)
    return {"sha256": source_hash, "parameters": len(weights), "updates": len(batches),
            "max_abs": max(errors.values()), "errors": errors}


with tempfile.TemporaryDirectory() as directory:
    results = {kind: verify(kind, Path(directory)) for kind in ("sequence", "token")}
report = {"backend": args.backend, "device": args.device, "name": device.get_info().name,
          "torch": torch.__version__, "sdk": str(sdk), "sdk_sha256": digest(sdk),
          "atol_rtol": tolerances, "cases": results}
if args.output:
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
