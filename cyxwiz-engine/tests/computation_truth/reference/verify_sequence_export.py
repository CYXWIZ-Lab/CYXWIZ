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
    model = generated(name)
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
        restored = generated(name)
        assert restored.network.load(path)
        np.testing.assert_allclose(restored.predict(inputs, lengths).to_numpy(), reference, atol=1e-6, rtol=1e-6)
    assert device.is_active()
    print(name, "max score error", np.max(abs(result - expected)), "input gradient error",
          np.max(abs(dx - x.grad.numpy())), len(grads), "parameter gradients passed", flush=True)


def generated(name):
    src = dump.split("BEGIN " + name + "\n", 1)[1].split("\nEND " + name, 1)[0]
    scope = {"__name__": "generated"}
    exec(compile(src, name, "exec"), scope)
    return scope["GeneratedModel"]()


def check_dtypes():
    # The NumPy descriptors for C int and long can compare equal without
    # being the same object, particularly on Windows after integer arithmetic.
    for dtype in ("i", "l", "q", "f", "d", "B"):
        values = np.arange(12, dtype=dtype).reshape(3, 4)[:, ::2]
        actual = tensor(values).to_numpy()
        assert actual.dtype == values.dtype
        np.testing.assert_array_equal(actual, values)
    for dtype in (np.dtype("i4").newbyteorder("S"), np.uint32, np.int16):
        with np.testing.assert_raises(RuntimeError):
            tensor(np.arange(3, dtype=dtype))
    print("Native NumPy aliases, strides and invalid dtypes passed", flush=True)


def check_tokens():
    model = generated("tags")
    gru = torch.nn.GRU(3, 4, batch_first=True, bidirectional=True)
    head = torch.nn.Linear(8, 4)
    x = torch.tensor(values, requires_grad=True)
    packed = torch.nn.utils.rnn.pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
    seq, _ = gru(packed)
    output = head(torch.nn.utils.rnn.pad_packed_sequence(seq, batch_first=True)[0])
    params = {"layer1." + k: v for k, v in head.named_parameters()}
    for direction, suffix in (("forward", ""), ("reverse", "_reverse")):
        for name, key in (("weight_ih", "W_ih"), ("weight_hh", "W_hh"), ("bias_ih", "b_ih"), ("bias_hh", "b_hh")):
            params[f"layer0.layer0.{direction}.{key}"] = getattr(gru, name + "_l0" + suffix)
    labels = np.arange(15, dtype=np.int32).reshape(3, 5) % 4
    labels[0, 2] = -7  # An explicitly ignored real position.
    labels[mask] = -7
    loss = torch.nn.functional.cross_entropy(output.flatten(0, 1), torch.tensor(labels).long().flatten(),
                                             ignore_index=-7)
    loss.backward()
    native = model.network.get_parameters()
    model.network.set_parameters({k: tensor(v.detach().numpy().reshape(native[k].shape())) for k, v in params.items()})
    noisy = labels.copy()
    noisy[mask] = 999
    masked = cx.mask_token_targets(tensor(noisy), lengths, -7)
    np.testing.assert_array_equal(masked.to_numpy(), labels)
    with np.testing.assert_raises(ValueError):
        cx.mask_token_targets(tensor(noisy.astype(np.float32)), lengths)
    with np.testing.assert_raises(ValueError):
        model.train_batch(tensor(values), tensor(labels[:, :3].copy()), lengths)
    logits = model.forward(tensor(values), True, lengths)
    np.testing.assert_allclose(logits.to_numpy()[~mask], output.detach().numpy()[~mask], atol=3e-5)
    dlogits = model.loss.backward(logits, masked)
    np.testing.assert_array_equal(dlogits.to_numpy()[labels == -7], 0)
    dx = model.network.backward(dlogits).to_numpy()
    np.testing.assert_allclose(dx, x.grad.numpy(), atol=3e-5)
    perturbed = values.copy()
    perturbed[mask] = -400
    actual = model.train_batch(tensor(perturbed), tensor(noisy), lengths).to_numpy().item()
    np.testing.assert_allclose(actual, loss.item(), atol=3e-5)
    grads = model.network.get_gradients()
    assert grads.keys() == params.keys()
    for k, v in params.items():
        np.testing.assert_allclose(grads[k].to_numpy().reshape(v.shape), v.grad.numpy(), atol=3e-5, err_msg=k)
    after = model.predict(tensor(values), lengths).to_numpy()
    assert np.isfinite(after).all() and not np.array_equal(after[~mask], logits.to_numpy()[~mask])
    print("tags loss error", abs(actual - loss.item()), "input gradient error", np.max(abs(dx - x.grad.numpy())),
          len(params), "parameter gradients passed", flush=True)


def expected_audio(samples, feature):
    # Independent float64 periodic Hann, one-sided FFT, HTK filters and DCT-II.
    padded = np.pad(samples, 16, mode="reflect")
    frames = np.lib.stride_tricks.sliding_window_view(padded, 32)[::8]
    power = abs(np.fft.rfft(frames * np.hanning(33)[:-1])) ** 2
    if feature != "spec":
        hz = np.arange(17)[:, None] * 250
        edges = 700 * (10 ** np.linspace(0, np.log10(1 + 4000 / 700), 8) - 1)
        rising = (hz - edges[:-2]) / (edges[1:-1] - edges[:-2])
        falling = (edges[2:] - hz) / (edges[2:] - edges[1:-1])
        power = power @ np.maximum(0, np.minimum(rising, falling))
    db = 10 * np.log10(np.maximum(power, 1e-10))
    db = np.maximum(db, db.max() - 45)
    if feature == "mfcc":
        dct = np.cos((np.arange(6)[:, None] + 0.5) * np.arange(4) * np.pi / 6) / np.sqrt(3)
        dct[:, 0] /= np.sqrt(2)
        db = db @ dct
    return db


def check_audio(folder):
    import wave
    rng = np.random.default_rng(61)
    paths, samples = [], []
    for i, (rate, size, channels) in enumerate([(8000, 80, 2), (8000, 41, 1), (8000, 80, 1), (16000, 123, 1)]):
        path = folder / f"speaker é {i}.wav"
        pcm = rng.integers(-16000, 16000, size=(size, channels), dtype=np.int16)
        with wave.open(str(path), "wb") as wav:
            wav.setparams((channels, 2, rate, 0, "NONE", ""))
            wav.writeframes(pcm.astype("<i2").tobytes())
        paths.append(path)
        signal = pcm.mean(axis=1) / 32768
        if rate == 16000:
            # Independent Hann-windowed sinc reference for 2:1 downsampling.
            offsets = np.arange(size) - np.arange(0, size, 2)[:, None]
            t = np.clip(offsets * 0.495, -6, 6)
            signal = (0.495 * np.sinc(t) * np.cos(t * np.pi / 12) ** 2) @ signal
        samples.append(signal)
    # A one-sample clip contributes a single raw step. With a centred
    # reflective window the engine first extends it to n_fft / 2 + 1.
    tiny = folder / "tiny.wav"
    with wave.open(str(tiny), "wb") as wav:
        wav.setparams((1, 2, 8000, 0, "NONE", ""))
        wav.writeframes(b"\x00\x20")
    one, counts = cx.AudioProcessing.load_batch([tiny], 8000)
    assert counts == [1]
    np.testing.assert_array_equal(one.to_numpy(), [[[0.25]]])
    mixed, counts = cx.AudioProcessing.load_batch([paths[0], tiny], 8000, feature="spectrogram",
                                                  n_fft=32, hop_length=8, scale="db", top_db=45)
    assert counts == [11, 3]
    ref = expected_audio(np.pad([0.25], (0, 16)), "spec")
    np.testing.assert_allclose(mixed.to_numpy()[1, :3], ref, atol=4e-4, rtol=2e-5)
    np.testing.assert_array_equal(mixed.to_numpy()[1, 3:], 0)
    print("One-sample clip and minimum reflective frame passed", flush=True)
    invalid = folder / "broken.wav"
    for bad in ([], [invalid], paths[:1] + [invalid]):
        with np.testing.assert_raises(ValueError):
            cx.AudioProcessing.load_batch(bad, 8000)
        invalid.write_bytes(b"invalid wave")
    for bad in (dict(sample_rate=0), dict(sample_rate=8000, max_samples=-1),
                dict(sample_rate=8000, feature="mel", n_fft=-3), dict(sample_rate=8000, unknown=12)):
        with np.testing.assert_raises(ValueError):
            cx.AudioProcessing.load_batch(paths, **bad)
    labels = [0, 1, 2, 1]
    for name in ("raw", "spec", "mel", "mfcc"):
        model = generated(name)
        rows, real = model.load_audio(paths)
        batch = rows.to_numpy()
        assert real == ([64, 41, 64, 62] if name == "raw" else [11, 6, 11, 8]), real
        error = 0
        for i, path in enumerate(paths):
            single, counts = model.load_audio([path])
            assert counts == [real[i]]
            values = batch[i, :real[i]]
            np.testing.assert_allclose(values, single.to_numpy()[0, :real[i]], atol=2e-4, rtol=1e-5)
            np.testing.assert_array_equal(batch[i, real[i]:], 0)
            ref = samples[i][:64, None] if name == "raw" else expected_audio(samples[i], name)
            error = max(error, np.max(abs(values - ref)))
            np.testing.assert_allclose(values, ref, atol=4e-4, rtol=2e-5)
        before = model.predict_audio(paths).to_numpy()
        with np.testing.assert_raises(ValueError):
            model.train_audio(paths, [0, 1, 2, 2 ** 32])
        with np.testing.assert_raises(ValueError):
            model.train_audio(paths, [0.0, 1.5, 2.0, 1.0])
        model.train_audio(paths, labels, batch_size=3, epochs=3)
        assert model.loss.margin == 0.25
        result = model.predict_audio(paths).to_numpy()
        assert result.shape == (4, 3) and np.isfinite(result).all() and not np.array_equal(result, before)
        assert device.is_active()
        print(name, batch.shape, "max feature error", error, "mixed rates, train and predict passed", flush=True)


check_dtypes()
check_tokens()
with tempfile.TemporaryDirectory() as tmp:
    check_audio(Path(tmp))

for cell in ("rnn", "gru", "lstm"):
    for speaker_head in (False, True):
        check(cell, speaker_head)
print("PASS")
