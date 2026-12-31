"""Compare generated sequence and speaker models with packed PyTorch.

Use --runtime <build>/bin/Release, --backend BACKEND, --device N and --dll-dir for
each required DLL folder. Only run the output of a trusted local build.
"""
import argparse
import os
from pathlib import Path
import subprocess
import sys
from arrayfire_test_device import activate_device, add_device_arguments
import tempfile

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--runtime", required=True, type=Path)
add_device_arguments(parser)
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
device = activate_device(cx, args)

# Keep compiler diagnostics out of the Python source, including when
# the parent has redirected its standard handles.
dump = subprocess.check_output([runtime / exe, "--dump-sequence"], text=True, stdin=subprocess.DEVNULL)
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
    model = scope["GeneratedModel"]()
    assert device.is_active(), f"{name} changed the active device during construction"
    return model


def check_plain():
    # Also execute the entry point in an embedded interpreter where the
    # application has already chosen a device and AF_BACKEND may be unset.
    x = tensor(np.ones((2, 8), dtype=np.float32))
    for explicit in (True, False):
        if explicit:
            model = generated("plain")
        else:
            backend_name = os.environ.pop("AF_BACKEND")
            try:
                src = dump.split("BEGIN plain\n", 1)[1].split("\nEND plain", 1)[0]
                scope = {"__name__": "__main__"}
                exec(compile(src, "plain", "exec"), scope)
                model = scope["model"]
            finally:
                os.environ["AF_BACKEND"] = backend_name
        assert device.is_active(), "plain model changed the selected device"
        y = model.forward(x).to_numpy()
        assert y.shape == (2, 3) and np.isfinite(y).all() and device.is_active()
    lazy = generated("lazy")
    assert lazy.layer0 is None
    first = lazy.forward(x).to_numpy()
    layer = lazy.layer0
    assert layer is not None and first.shape == (2, 3)
    np.testing.assert_allclose(lazy.forward(x).to_numpy(), first, atol=1e-6)
    assert lazy.layer0 is layer and device.is_active()
    print("Dense forward kept the selected device with and without AF_BACKEND", flush=True)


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
        assigned = model.train_audio(paths, labels, batch_size=3, epochs=3, pre_split=True)
        np.testing.assert_array_equal(assigned, 0)
        assert model.loss.margin == 0.25
        result = model.predict_audio(paths).to_numpy()
        assert result.shape == (4, 3) and np.isfinite(result).all() and not np.array_equal(result, before)
        assert device.is_active()
        print(name, batch.shape, "max feature error", error, "mixed rates, train and predict passed", flush=True)


def check_pipeline(folder):
    import json
    import wave

    ref = json.loads(dump.split("BEGIN audio_reference\n")[1].split("\nEND audio_reference")[0])
    model = generated("pipeline")
    ns = model.train_audio.__globals__
    cfg = ns["CONFIG"]
    labels = np.asarray(ref["labels"])
    default = generated("raw").train_audio.__globals__
    assert default["CONFIG"]["epochs"] == 10
    np.testing.assert_array_equal(default["_audio_parts"](labels, None), ref["defaults"])
    parts = ns["_audio_parts"](labels, None)
    np.testing.assert_array_equal(parts, ref["parts"])
    np.testing.assert_array_equal(ns["_audio_parts"](labels, ref["groups"]), ref["grouped"])
    np.testing.assert_array_equal(np.concatenate(list(ns["train_batches"](parts, 1))), ref["epoch_order"])
    assert ns["_audio_round"](cfg["seed"], 1) == ref["round"]
    with np.testing.assert_raises(ValueError):
        ns["_audio_parts"](labels, [1] * len(parts))
    print("Native split, whole groups, epoch order and draw round matched", flush=True)

    paths = []
    rng = np.random.default_rng(62)
    for i, size in enumerate([103, 27, 46, 87, 120, 42, 255, 103, 31, 56, 91, 24]):
        path = folder / f"clip{i}.wav"
        with wave.open(str(path), "wb") as wav:
            wav.setparams((1, 2, 16000 if i == 6 else 8000, 0, "NONE", ""))
            wav.writeframes(rng.integers(-11000, 11000, size=size, dtype=np.int16).astype("<i2").tobytes())
        paths.append(path)

    load = cx.AudioProcessing.load_batch
    def raw(rows, **options):
        return load([paths[i] for i in rows], 8000, **options)[0].to_numpy()[:, :, 0]

    for i in (0, 6):
        full = raw([i])[0]
        start = (len(full) - 64) // 2
        for mode, at in (("head", 0), ("centre", start), ("random", start)):
            crop = raw([i], max_samples=64, clip_mode=mode)
            np.testing.assert_allclose(crop[0], full[at:at+64], atol=2e-6, rtol=1e-5)
    # A non-integer ratio needs both filter history and the right resampling
    # phase at the start of a window, well past the first input block.
    source = folder / "offset.wav"
    with wave.open(str(source), "wb") as wav:
        wav.setparams((1, 2, 44100, 0, "NONE", ""))
        wav.writeframes(rng.integers(-10000, 10000, size=6617, dtype=np.int16).astype("<i2").tobytes())
    full = load([source], 16000)[0].to_numpy()
    centre = load([source], 16000, clip_mode="centre", max_samples=375)[0].to_numpy()
    at = (full.shape[1] - 375) // 2
    np.testing.assert_allclose(centre, full[:, at:at+375], atol=2e-6, rtol=1e-5)
    opts = dict(max_samples=64, clip_mode="random", draw_round=ref["round"], training=True)
    crop = raw([0], row_ids=[0], **opts)[0]
    np.testing.assert_array_equal(crop, raw([0])[0, ref["start"]:ref["start"]+64])
    gained = raw([0], gain_probability=1, gain_min_db=6, gain_max_db=6, **opts)
    np.testing.assert_allclose(gained[0], crop * 10**0.3, atol=1e-6)
    noise = dict(noise_probability=1, snr_min_db=13, snr_max_db=13, **opts)
    noisy = raw([0, 7], row_ids=[0, 7], **noise)
    np.testing.assert_allclose(noisy, raw([7, 0], row_ids=[7, 0], **noise)[::-1], atol=1e-6)
    snr = 10 * np.log10(np.sum(crop**2) / np.sum((noisy[0] - crop)**2))
    np.testing.assert_allclose(snr, 13, atol=2e-3)
    fixed = raw([0, 1], statistics="same", means=[0.1], deviations=[0.5])
    per_clip = raw([0, 1], statistics="per_clip")
    for i in (0, 1):
        full = raw([i])[0]
        np.testing.assert_allclose(fixed[i, :len(full)], (full - 0.1) / 0.5, atol=1e-6)
        np.testing.assert_allclose(per_clip[i, :len(full)], (full - full.mean()) / full.std(), atol=1e-6)
        np.testing.assert_array_equal(per_clip[i, len(full):], 0)
    for bad in (dict(clip_mode="centre"), dict(row_ids=[-1]), dict(row_ids=[]), dict(statistics="per_bin"),
                dict(gain_max_db=1000), dict(snr_min_db=-1000), dict(gain_min_db=-1000),
                dict(gain_probability=np.nan), dict(freq_masks=11), dict(clip_mode="bad"),
                dict(statistics="same", means=[0], deviations=[0])):
        with np.testing.assert_raises(ValueError):
            load(paths[:1], 8000, **bad)
    print("Head/centre/random, resample phase, clean scaling, gain and noise SNR", snr, flush=True)

    with np.testing.assert_raises(ValueError):
        model.predict_audio(paths)
    for bad in (dict(row_ids=[]), dict(row_ids=[1]*len(paths)), dict(pre_split=True)):
        with np.testing.assert_raises(ValueError):
            model.train_audio(paths, labels, **bad)
    train = np.flatnonzero(parts == 0)
    drop = dict(cfg, drop_last="true")
    kept = np.concatenate(list(ns["train_batches"](parts, 1, drop)))
    np.testing.assert_array_equal(kept, ref["epoch_order"][:len(train) // 3 * 3])
    calls, seen = [], []
    step = model.train_batch
    read = model.load_audio
    manifest = np.arange(len(paths)) * 2 + 1

    def track(paths, **kwargs):
        if kwargs["phase"] == "train":
            seen.extend(kwargs["row_ids"])
        return read(paths, **kwargs)

    model.load_audio = track

    def record(x, y, lengths, epoch):
        calls.append((epoch, y.to_numpy().ravel().tolist()))
        return step(x, y, lengths, epoch=epoch)

    model.train_batch = record
    np.testing.assert_array_equal(model.train_audio(paths, labels, row_ids=manifest), parts)
    model.load_audio = read
    np.testing.assert_array_equal(seen[:len(train)], manifest[ref["epoch_order"]])
    assert calls == [(e, labels[rows].tolist()) for e in (1, 2) for rows in ns["train_batches"](parts, e)]
    assert [(m["epoch"], m["phase"], m["count"]) for m in model.audio_metrics] == [
        (2, "validation", sum(parts == 1)), (2, "test", sum(parts == 2))]
    stats = model.audio_statistics
    other = [path if p == 0 else folder / "missing.wav" for path, p in zip(paths, parts)]
    model._fit_audio(other, train, cfg["batch_size"])
    assert stats == model.audio_statistics
    x, real = load(paths, **cfg["audio"])
    original = x.to_numpy()
    frames = np.concatenate([original[i, :real[i]] for i in train]).astype(np.float64)
    mean, std = frames.mean(0), frames.std(0)
    np.testing.assert_allclose(stats["means"], mean, atol=2e-6, rtol=2e-5)
    np.testing.assert_allclose(stats["deviations"], std, atol=2e-6, rtol=2e-5)
    corrupted = original.copy()
    for i in range(len(paths)):
        corrupted[i, real[i]:] = np.nan
    avg, m2 = cx.AudioProcessing.batch_moments(tensor(corrupted), real).to_numpy()
    all_frames = np.concatenate([original[i, :real[i]] for i in range(len(real))]).astype(np.float64)
    np.testing.assert_allclose(avg, all_frames.mean(0), atol=2e-6, rtol=2e-5)
    np.testing.assert_allclose(m2, all_frames.var(0) * len(all_frames), atol=2e-6, rtol=2e-5)
    with np.testing.assert_raises(ValueError):
        cx.AudioProcessing.batch_moments(x, [real[0]+1, *real[1:]])

    def batch(m, phase, epoch=1, ids=range(len(paths))):
        data, counts = m.load_audio([paths[i] for i in ids], row_ids=ids, phase=phase, epoch=epoch)
        assert counts == [real[i] for i in ids]
        return data.to_numpy()

    clean = batch(model, "predict")
    for i, length in enumerate(real):
        np.testing.assert_allclose(clean[i, :length], (original[i, :length]-mean)/std, atol=1e-4, rtol=3e-5)
        np.testing.assert_array_equal(clean[i, length:], 0)
    np.testing.assert_array_equal(batch(model, "validation"), clean)
    actual = batch(model, "train")
    np.testing.assert_allclose(batch(model, "train", ids=range(len(paths)-1, -1, -1))[::-1], actual, atol=1e-5)
    assert not np.array_equal(batch(model, "train", 2), actual)
    boosted = load(paths, **cfg["audio"], row_ids=list(range(len(paths))), training=True, draw_round=ref["round"],
                   gain_probability=1, gain_min_db=6, gain_max_db=6)[0].to_numpy()
    masked = 0
    for i, length in enumerate(real):
        valid = actual[i, :length]
        expected = (boosted[i, :length] - mean) / std
        if i == 0:
            for first, end in ref["masked_bins"]:
                expected[:, first:end] = 0
            for first, end in ref["masked_frames"]:
                expected[first:end] = 0
            np.testing.assert_allclose(valid, expected, atol=1e-4, rtol=3e-5)
        np.testing.assert_allclose(valid[valid != 0], expected[valid != 0], atol=1e-4, rtol=3e-5)
        np.testing.assert_array_equal(actual[i, length:], 0)
        masked += np.count_nonzero(valid == 0)
    assert 0 < masked < sum(real) * cfg["input_size"]
    held = generated("all_parts")
    held.audio_statistics = stats
    noisy_val = batch(held, "validation")
    np.testing.assert_array_equal(noisy_val, batch(held, "test", epoch=5))
    np.testing.assert_array_equal(clean, batch(held, "predict"))
    assert not np.array_equal(clean, noisy_val)
    saved = folder / "pipeline.cyxmodel"
    scores = model.predict_audio(paths).to_numpy()
    assert scores.shape == (len(paths), 3) and np.isfinite(scores).all()
    model.save_audio(saved)
    restored = generated("pipeline")
    restored.load_trained_audio(saved)
    np.testing.assert_allclose(restored.predict_audio(paths).to_numpy(), scores, atol=2e-6)
    sidecar = Path(str(saved) + ".audio.json")
    state = json.loads(sidecar.read_text())
    state["statistics"]["deviations"][0] = 0
    sidecar.write_text(json.dumps(state))
    with np.testing.assert_raises(ValueError):
        restored.load_trained_audio(saved)
    assert device.is_active()
    print("Train-only fit, pad exclusion, masks, held-out replay, reload", len(calls), "updates,",
          masked, "masked values, max mean error", max(abs(mean - stats["means"])), flush=True)


def check_acoustics(folder):
    import wave

    def write(name, pcm, rate=8000):
        path = folder / name
        with wave.open(str(path), "wb") as f:
            f.setparams((1, 2, rate, 0, "NONE", ""))
            f.writeframes(np.asarray(pcm, dtype="<i2").tobytes())
        return path

    rng = np.random.default_rng(63)
    clips = [rng.integers(-8500, 8500, n, dtype=np.int16) for n in (103, 103, 27, 87, 85, 51)]
    paths = [write(f"sound{i}.wav", pcm) for i, pcm in enumerate(clips)]
    noise = [[321, -810, 257], [-218, 301, 184, 12, -917]]
    rooms = [[240, 16000, -8000, 0, 2000], [20000, 5000]]
    noise_paths = [write(f"noise{i}.wav", pcm) for i, pcm in enumerate(noise)]
    room_paths = [write(f"room{i}.wav", pcm) for i, pcm in enumerate(rooms)]
    load = cx.AudioProcessing.load_batch
    bank = cx.AudioRecordings(noise_paths, 8000)
    responses = cx.AudioRecordings(room_paths, 8000, rooms=True)
    options = dict(noise_bank=bank, recorded_noise_probability=1, recorded_snr_min_db=12,
                   recorded_snr_max_db=12, room_bank=responses, room_probability=1,
                   gain_probability=1, gain_min_db=6, gain_max_db=6, draw_round=314)
    # Reproduce native uniform draws independently in Python. Exercise both
    # direct-peak alignment and circular repetition of the selected noise.
    def counter(z):
        mask = (1 << 64) - 1
        z = (z + 0x9e3779b97f4a7c15) & mask
        z = ((z ^ (z >> 30)) * 0xbf58476d1ce4e5b9) & mask
        z = ((z ^ (z >> 27)) * 0x94d049bb133111eb) & mask
        return z ^ (z >> 31)

    def pick(row, index, n):
        key = counter(counter(314 ^ 0x41554731) ^ row)
        return ((2 * (counter(key ^ counter(index)) >> 41) + 1) * n) >> 24

    output, real = load(paths, 8000, **options)
    batch = output.to_numpy()
    error = 0
    for i, pcm in enumerate(clips):
        response = np.asarray(rooms[pick(i, 11, len(rooms))])
        impulse = response[np.abs(response).argmax():]
        dry = pcm / 32768 * 10**0.3
        wet = np.convolve(dry, impulse / impulse[0])[:len(dry)]
        added = np.asarray(noise[pick(i, 8, len(noise))], dtype=np.float64)
        added = np.resize(np.roll(added, -pick(i, 9, len(added))), len(wet))
        expected = wet + added * np.linalg.norm(wet) / np.linalg.norm(added) * 10**(-12/20)
        assert real[i] == len(expected)
        actual = batch[i, :real[i], 0]
        np.testing.assert_allclose(actual, expected, atol=5e-6, rtol=2e-5)
        np.testing.assert_array_equal(batch[i, real[i]:], 0)
        error = max(error, max(abs(actual-expected)))
    replay = load(paths[::-1], 8000, row_ids=list(reversed(range(len(paths)))), **options)[0].to_numpy()
    np.testing.assert_allclose(replay[::-1], batch, atol=5e-6)
    for bad in (dict(noise_bank=responses), dict(room_bank=bank), dict(room_probability=1),
                dict(recorded_noise_probability=1), dict(room_probability=1, rooms="made", echo_min_s=-1),
                dict(recorded_noise_probability=np.nan), dict(recorded_snr_min_db=-1000),
                dict(rooms="made", room_bank=responses), dict(noise_bank=cx.AudioRecordings(noise_paths, 4000))):
        with np.testing.assert_raises(ValueError):
            load(paths, 8000, **bad)
    with np.testing.assert_raises(ValueError):
        cx.AudioRecordings([], 8000)
    print("Recorded echo + noise, maximum waveform error", error, flush=True)

    # A bank larger than the device can be read in windows. Identical draws
    # must include the same resampler phase, wrap and dry (skipped) rows.
    with np.testing.assert_raises(ValueError):
        cx.AudioRecordings(noise_paths, 8000, storage="other")
    streams = dict(options, noise_bank=cx.AudioRecordings(noise_paths, 8000, storage="stream"),
                   room_bank=cx.AudioRecordings(room_paths, 8000, rooms=True, storage="stream"))
    streamed, steps = load(paths, 8000, **streams)
    assert steps == real
    np.testing.assert_allclose(streamed.to_numpy(), batch, atol=5e-6)
    mixed = dict(recorded_noise_probability=0.5, room_probability=0.5)
    for opts, expected in [(streams, options), (dict(streams, **mixed), dict(options, **mixed))]:
        actual = load(paths[:1] * 8, 8000, **opts)[0].to_numpy()
        reference = load(paths[:1] * 8, 8000, **expected)[0].to_numpy()
        np.testing.assert_allclose(actual, reference, atol=5e-6)

    # Force both a single wrap and an interior window at several source
    # rates. The second row must match the same draw loaded on its own.
    worst = 0.0
    for rate in (44100, 8000, 4000):
        src = [write("long.wav", rng.integers(-14000, 14000, 7893, dtype=np.int16), rate)]
        n = (7893 * 8000 + rate - 1) // rate
        ids = [next(i for i in range(10000) if (pick(i, 9, n) + len(clips[0]) > n) == wrap)
               for wrap in (True, False)]
        def from_bank(storage):
            return load(paths[:2], 8000, row_ids=ids, draw_round=314, recorded_noise_probability=1,
                        noise_bank=cx.AudioRecordings(src, 8000, storage=storage))[0].to_numpy()
        a, b = from_bank("device"), from_bank("stream")
        np.testing.assert_allclose(a, b, atol=5e-6, rtol=2e-5)
        worst = max(worst, float(np.max(abs(a - b))))
        row = load(paths[1:2], 8000, row_ids=ids[1:], draw_round=314, recorded_noise_probability=1,
                   noise_bank=cx.AudioRecordings(src, 8000, storage="stream"))[0].to_numpy()
        np.testing.assert_allclose(row[0], b[1], atol=5e-6)

    # Rows that skip noise must not touch a stale file, even when a
    # neighbouring row does use noise from another recording.
    missing = write("removed.wav", noise[0])
    on_demand = cx.AudioRecordings([missing, noise_paths[1]], 8000, storage="stream")
    missing.unlink()
    apply_second = next(i for i in range(1000) if pick(i, 6, 2) == 0 and pick(i, 8, 2) == 1)
    skip = next(i for i in range(1000) if pick(i, 6, 2) == 1)
    use_first = next(i for i in range(1000) if pick(i, 6, 2) == 0 and pick(i, 8, 2) == 0)
    params = dict(draw_round=314, recorded_noise_probability=0.5, noise_bank=on_demand)
    mixed_rows = load(paths[:2], 8000, row_ids=[skip, apply_second], **params)[0].to_numpy()
    np.testing.assert_array_equal(mixed_rows[0, :, 0], clips[0] / 32768)
    with np.testing.assert_raises(ValueError):
        load(paths[:1], 8000, row_ids=[use_first], **params)
    write("removed.wav", [7, 1])
    with np.testing.assert_raises(ValueError):
        load(paths[:1], 8000, row_ids=[use_first], **params)
    print("Streamed banks, wraps, skipped draws and stale files passed, maximum window error", worst, flush=True)

    # Full random crops can start on different resampler phases. Their
    # packed CUDA path must also match each independent read at that phase.
    resampled = [write(f"phase{i}.wav", rng.integers(-10000, 10000, n, dtype=np.int16), 44100)
                 for i, n in enumerate((6561, 7717, 8211, 463))]
    windows = dict(max_samples=375, clip_mode="random", training=True, draw_round=563,
                   feature="mel", n_fft=64, n_mels=12, hop_length=16, scale="log")
    ids = [42, 17, 86, 1]
    together, counts = load(resampled, 16000, row_ids=ids, **windows)
    values = together.to_numpy()
    for i, path in enumerate(resampled):
        alone, steps = load([path], 16000, row_ids=[ids[i]], **windows)
        assert steps == [counts[i]]
        np.testing.assert_allclose(values[i], alone.to_numpy()[0], atol=2e-4, rtol=3e-5)
        np.testing.assert_array_equal(values[i, counts[i]:], 0)
    with np.testing.assert_raises(ValueError):
        cx.AudioRecordings([folder / "missing-noise.wav"], 8000)
    with np.testing.assert_raises(ValueError):
        cx.AudioRecordings([write("too-long.wav", np.zeros(1048577, dtype=np.int16))], 8000, rooms=True)
    with np.testing.assert_raises(ValueError):
        load(paths[:1], 192000, rooms="made", room_probability=1, echo_max_s=10)
    # A one-tap room is the identity. A short recording can be resampled
    # once in the bank and wrapped many times without changing its SNR.
    one = cx.AudioRecordings([write("one.wav", [123])], 8000, rooms=True)
    dry = load(paths[:1], 8000)[0].to_numpy()
    np.testing.assert_array_equal(load(paths[:1], 8000, room_bank=one, room_probability=1)[0].to_numpy(), dry)
    other_rate = cx.AudioRecordings([write("down.wav", clips[2], 16000)], 8000)
    mix = load(paths[:1], 8000, noise_bank=other_rate, recorded_noise_probability=1,
               recorded_snr_min_db=8, recorded_snr_max_db=8)[0].to_numpy()
    np.testing.assert_allclose(20 * np.log10(np.linalg.norm(dry) / np.linalg.norm(mix-dry)), 8, atol=2e-4)
    print("Per-row resampler phases, source size limits, single tap and 8 dB resampled noise passed", flush=True)

    # Original mono samples can be reused across rates and crops. The
    # cached buffer never contains a training draw or fitted features.
    with np.testing.assert_raises(ValueError):
        cx.AudioClipCache(max_bytes=-1)
    with np.testing.assert_raises(ValueError):
        cx.AudioClipCache(max_bytes=2**32 + 1)
    cache = cx.AudioClipCache(max_bytes=1024)
    probe = write("mutable.wav", clips[0])
    header = cx.AudioProcessing.read_audio_header(probe)
    assert header.valid and header.frames == len(clips[0]) and header.sample_format == "16-bit"
    assert not cx.AudioProcessing.read_audio_header(folder / "absent.wav").valid
    first = load([probe], 8000, clip_cache=cache)[0].to_numpy()
    assert 0 < cache.bytes_used <= 1024
    load(paths[1:4], 8000, clip_cache=cache)
    assert 0 < cache.bytes_used <= 1024
    np.testing.assert_array_equal(load([probe], 8000, clip_cache=cache)[0].to_numpy(), first)
    write("mutable.wav", clips[2])
    after, actual_lengths = load([probe], 8000, clip_cache=cache)
    assert actual_lengths == [len(clips[2])]
    np.testing.assert_array_equal(after.to_numpy()[0, :, 0], clips[2] / 32768)
    probe.unlink()
    with np.testing.assert_raises(ValueError):
        load([probe], 8000, clip_cache=cache)
    cache.clear()
    assert cache.bytes_used == 0
    tiny = cx.AudioClipCache(max_bytes=16)
    np.testing.assert_array_equal(load(paths[:1], 8000, clip_cache=tiny)[0].to_numpy(), first)
    assert tiny.bytes_used == 0
    wide = cx.AudioClipCache()
    for draw in (563, 564):
        params = dict(windows, draw_round=draw, row_ids=ids)
        cold, valid = load(resampled, 16000, **params)
        hit, cached_valid = load(resampled, 16000, clip_cache=wide, **params)
        assert valid == cached_valid
        np.testing.assert_allclose(hit.to_numpy(), cold.to_numpy(), atol=2e-4, rtol=3e-5)
    print("Clip cache, stale files, bounded retention and random resampled crops passed", flush=True)

    # Independent PCM -> periodic Hann -> FFT -> HTK Mel -> PCEN.
    mono = clips[0].astype(np.float64) / 32768
    signal = np.r_[mono[0], mono[1:] - 0.97 * mono[:-1]]
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(signal, 16, mode="reflect"), 32)[::8]
    magnitude = abs(np.fft.rfft(frames * np.hanning(33)[:-1]))
    frequencies = np.arange(17) * 250
    edges = 700 * (10 ** np.linspace(0, np.log10(1 + 4000 / 700), 8) - 1)
    rising = (frequencies[:, None] - edges[:-2]) / (edges[1:-1] - edges[:-2])
    falling = (edges[2:] - frequencies[:, None]) / (edges[2:] - edges[1:-1])
    mel = magnitude**2 @ np.maximum(0, np.minimum(rising, falling))

    def pcen(tau):
        w = 2 / (np.sqrt(1 + 4 * (tau * 8000 / 8)**2) + 1)
        level = mel.copy()
        for i in range(1, len(mel)):
            level[i] = level[i-1] * (1-w) + w * mel[i]
        return np.sqrt(mel/(level + 1e-6)**0.98 + 2) - np.sqrt(2)

    def delta(x):
        edge = np.pad(x, ((3, 3), (0, 0)), mode="edge")
        return sum(k * edge[3+k:3+k+len(x)] for k in range(-3, 4)) / 28

    values = pcen(0.2)
    centroid = magnitude @ frequencies / magnitude.sum(1)
    bandwidth = np.sqrt((magnitude * (frequencies - centroid[:, None])**2).sum(1) / magnitude.sum(1))
    rolloff = frequencies[(magnitude.cumsum(1) >= 0.9 * magnitude.sum(1)[:, None]).argmax(1)]
    expected = np.column_stack((values, delta(values), delta(delta(values)),
                                np.sqrt((frames**2).mean(1)), np.count_nonzero(np.diff(frames < -1e-10), axis=1)/32,
                                centroid, bandwidth, rolloff))
    model = generated("sources")
    cfg = model.train_audio.__globals__["CONFIG"]
    spec = dict(cfg["audio"], clip_mode="whole", max_samples=0)
    features, lengths = load(paths, **spec)
    actual = features.to_numpy()
    assert actual.shape == (6, 13, 23) and lengths == [13, 13, 4, 11, 11, 7]
    np.testing.assert_allclose(actual[0], expected, atol=3e-5, rtol=3e-5)
    short = load(paths[:1], **dict(spec, pcen_time_constant=1e-13))[0].to_numpy()[0, :, :6]
    np.testing.assert_allclose(short, pcen(1e-13), atol=3e-5, rtol=3e-5)
    for i, n in enumerate(lengths):
        alone = load([paths[i]], **spec)[0].to_numpy()[0]
        np.testing.assert_allclose(actual[i, :n], alone, atol=3e-5, rtol=3e-5)
        np.testing.assert_array_equal(actual[i, n:], 0)
    masked = load(paths, **spec, freq_mask_probability=1, freq_masks=2, freq_mask_bins=5)[0].to_numpy()
    np.testing.assert_array_equal(masked[:, :, 18:], actual[:, :, 18:])
    mask = (masked[:, :, :6] == 0)
    assert np.any(mask & (actual[:, :, :6] != 0))
    for block in (6, 12):
        np.testing.assert_array_equal(masked[:, :, block:block+6], np.where(mask, 0, actual[:, :, block:block+6]))
    for bad in (dict(delta_win_length=100), dict(preemphasis=1.1), dict(rolloff_share=0),
                dict(pcen_time_constant=0), dict(feature="mfcc"), dict(deltas="bad")):
        with np.testing.assert_raises(ValueError):
            load(paths, **dict(spec, **bad))
    print("Preemphasis, PCEN, two deltas and five frame values, max errors",
          np.max(abs(actual[0, :, :20]-expected[:, :20])), np.max(abs(actual[0, :, 20:]-expected[:, 20:])), flush=True)

    labels = [0, 1, 0, 1, 2, 2]
    with np.testing.assert_raises(ValueError):
        model.train_audio(paths, labels)
    model.set_recordings(noise_paths=paths[:1], room_paths=room_paths)
    with np.testing.assert_raises(ValueError):
        model.train_audio(paths, labels)
    model.set_recordings(noise_paths=noise_paths, room_paths=room_paths, storage="stream")
    cache = cx.AudioClipCache()
    parts = model.train_audio(paths, labels, clip_cache=cache)
    assert cache.bytes_used > 0
    streamed, streamed_steps = model.load_audio(paths, phase="train", row_ids=range(len(paths)), clip_cache=cache)
    model.set_recordings(noise_paths=noise_paths, room_paths=room_paths)
    resident, steps = model.load_audio(paths, phase="train", row_ids=range(len(paths)))
    assert streamed_steps == steps
    np.testing.assert_allclose(streamed.to_numpy(), resident.to_numpy(), atol=5e-6)
    assert list(np.bincount(parts)) == [4, 1, 1]
    scores = model.predict_audio(paths, clip_cache=cache).to_numpy()
    assert np.isfinite(scores).all()
    saved = folder / "recordings.cyxmodel"
    model.save_audio(saved)
    clean = generated("sources")
    clean.load_trained_audio(saved)
    np.testing.assert_allclose(clean.predict_audio(paths).to_numpy(), scores, atol=2e-6)
    with np.testing.assert_raises(ValueError):
        model.set_recordings(noise_paths=noise_paths, room_paths=[])
    with np.testing.assert_raises(ValueError):
        model.train_audio(paths, labels)
    made = generated("made")
    made.train_audio(paths, labels, epochs=1)
    assert np.isfinite(made.predict_audio(paths).to_numpy()).all()
    assert device.is_active()
    print("Recorded and generated rooms trained, clean reload and failed replacement passed", flush=True)


check_plain()
check_dtypes()
check_tokens()
with tempfile.TemporaryDirectory() as tmp:
    check_audio(Path(tmp))
    check_pipeline(Path(tmp))
    check_acoustics(Path(tmp))

for cell in ("rnn", "gru", "lstm"):
    for speaker_head in (False, True):
        check(cell, speaker_head)
assert device.is_active(), "generated model changed the active ArrayFire device"
print("PASS")
