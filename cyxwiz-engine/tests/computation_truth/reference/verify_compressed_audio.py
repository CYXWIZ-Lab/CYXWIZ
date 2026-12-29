"""Check exact decoded windows and cached audio batches on CPU or CUDA.

Pass --runtime <build>/bin/Release, --backend and any --dll-dir arguments.
FFmpeg with FLAC, Vorbis, LAME and Opus encoders creates the test fixtures.
The reference for each lossy encoding is its own sequential decode.
"""
import argparse
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import time
import wave

import numpy as np


def check_windows(cx, path, decoded, retains_window):
    # A full decode exceeds this budget, a one-second source window fits.
    audio = cx.AudioProcessing
    budget = 512 * 1024
    cache = cx.AudioClipCache(max_bytes=budget)
    first = (len(decoded) - 16000) // 2
    for current in (cache, cache, cx.AudioClipCache(max_bytes=16)):
        x, lengths = audio.load_batch([path], 16000, max_samples=16000, clip_mode="centre",
                                      clip_cache=current)
        assert lengths == [16000]
        np.testing.assert_allclose(x.to_numpy()[0, :, 0], decoded[first:first + 16000], atol=2e-6, rtol=1e-5)
        if current is cache and retains_window:
            assert 0 < current.bytes_used <= budget
        else:
            assert current.bytes_used == 0

    # Neither a full read nor a head crop may use a cached middle window.
    for cap in (0, 509):
        opts = dict(clip_mode="head", max_samples=cap) if cap else {}
        x, lengths = audio.load_batch([path], 16000, clip_cache=cache, **opts)
        assert lengths == [cap or len(decoded)]
        np.testing.assert_allclose(x.to_numpy()[0, :, 0], decoded[:cap or None], atol=2e-6, rtol=1e-5)

    # Exercise redraw, reuse and two different live views of one recording.
    for draw, rows in ((35, [309]), (35, [309]), (36, [309, 778]), (37, [778])):
        opts = dict(clip_mode="random", training=True, draw_round=draw, max_samples=8123, row_ids=rows)
        paths = [path] * len(rows)
        plain = audio.load_batch(paths, 16000, **opts)[0].to_numpy()
        cached = audio.load_batch(paths, 16000, clip_cache=cache, **opts)[0].to_numpy()
        np.testing.assert_allclose(cached, plain, atol=2e-6, rtol=1e-5)
        assert cache.bytes_used <= budget
    cache.clear()
    assert cache.bytes_used == 0


def check_grouped_draws(cx, path, decoded, retains_window):
    # Distinct draws of the same file used to pin just the first range.
    # Revisit them in another order with partial hits and force eviction.
    audio = cx.AudioProcessing
    budget = 512 * 1024
    cache = cx.AudioClipCache(max_bytes=budget)
    count = 8123

    def start(row):
        def counter(value):
            mask = (1 << 64) - 1
            value = (value + 0x9e3779b97f4a7c15) & mask
            value = ((value ^ (value >> 30)) * 0xbf58476d1ce4e5b9) & mask
            value = ((value ^ (value >> 27)) * 0x94d049bb133111eb) & mask
            return value ^ (value >> 31)
        return counter(35 ^ counter(row)) % (len(decoded) - count + 1)

    def run(rows, current):
        x, lengths = audio.load_batch([path] * len(rows), 16000, clip_mode="random", training=True,
                                      draw_round=35, row_ids=rows, max_samples=count, clip_cache=current)
        actual = x.to_numpy()
        assert actual.shape == (len(rows), count, 1) and actual.dtype == np.float32
        assert lengths == [count] * len(rows)
        expected = np.stack([decoded[start(row):start(row) + count] for row in rows])
        np.testing.assert_allclose(actual[:, :, 0], expected, atol=2e-6, rtol=1e-5)
        if current is not None:
            assert current.bytes_used <= budget

    rows = [309, 778, 13, 309]
    run(rows, None)
    for current in (None, cache):
        # A single shared source interval must still produce every row.
        centre = audio.load_batch([path] * 3, 16000, clip_mode="centre", max_samples=count,
                                  clip_cache=current)[0].to_numpy()
        first = (len(decoded) - count) // 2
        expected = np.repeat(decoded[None, first:first + count], 3, axis=0)
        np.testing.assert_allclose(centre[:, :, 0], expected, atol=2e-6, rtol=1e-5)
    cache.clear()
    run(rows[:1], cache)
    one = cache.bytes_used
    run(rows, cache)
    if retains_window:
        assert 0 < one < cache.bytes_used <= budget, (one, cache.bytes_used)
    else:
        assert cache.bytes_used == 0
    used = cache.bytes_used
    run(rows[::-1], cache)
    assert cache.bytes_used == used
    run([13, 312, 776, 778], cache)
    for base in range(0, 20, 4):
        run(list(range(base, base + 4)), cache)
    run(rows, cache)
    if path.suffix == ".ogg":
        # Each miss must match the complete decode, including the last
        # partial Vorbis block and positions following an eviction.
        tail = max(range(4096), key=start)
        assert start(tail) + count > len(decoded) - 512
        for row in (913, 101, tail, 712, tail):
            run([row], cache)
    cache.clear()
    assert cache.bytes_used == 0


def check_channel_mix(cx, folder):
    # All files encode the same channel mean. The odd frame count crosses
    # decoder block boundaries and does not evenly divide the rate ratio.
    rate = 44100
    mono = np.random.default_rng(67).integers(-12000, 12000, rate * 5 + 19, dtype="<i2")
    spread = np.arange(len(mono), dtype=np.int32) % 8192
    paths = []
    audio = cx.AudioProcessing
    for channels in (1, 2, 3):
        path = folder / f"mix-{channels}.flac"
        tracks = [mono] if channels == 1 else [mono + spread, mono - spread]
        if channels == 3:
            tracks.append(mono)
        pcm = np.stack(tracks, axis=1).astype("<i2")
        subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-f", "s16le", "-ar", str(rate),
                        "-ac", str(channels), "-channel_layout", {1: "mono", 2: "stereo", 3: "3.0"}[channels],
                        "-i", "-", "-threads", "1", "-c:a", "flac", str(path)],
                       input=pcm.tobytes(), check=True)
        facts = audio.check_audio(path)
        assert facts.valid and facts.channels == channels and facts.frames == len(mono)
        np.testing.assert_array_equal(audio.read_audio(path).samples, mono / 32768)
        paths.append(path)

    options = dict(clip_mode="centre", max_samples=16001)
    reference = audio.load_batch(paths[:1], 16000, **options)[0].to_numpy()
    for cache in (None, cx.AudioClipCache(max_bytes=4 * 1024 * 1024)):
        batch, lengths = audio.load_batch(paths, 16000, clip_cache=cache, **options)
        assert lengths == [16001] * 3
        np.testing.assert_allclose(batch.to_numpy(), np.repeat(reference, 3, axis=0), atol=2e-6, rtol=1e-5)
    print("FLAC channel means and resampled crops match alone and in a batch")


def check_estimated_length(cx, folder):
    # The short, quiet first frames give some decoders a very high duration
    # estimate when the VBR stream omits its Xing frame count.
    path = folder / "estimated.mp3"
    data = np.random.default_rng(65).integers(-11000, 11000, 16000 * 18 + 128, dtype="<i2")
    data[:16000 * 5] = 0
    cache = cx.AudioClipCache(max_bytes=512 * 1024)
    audio = cx.AudioProcessing
    for pcm in (data, data[16000 * 6:]):
        subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-f", "s16le", "-ar", "16000",
                        "-ac", "1", "-i", "-", "-threads", "1", "-c:a", "libmp3lame", "-q:a", "4",
                        "-write_xing", "0", str(path)], input=pcm.tobytes(), check=True)
        facts = audio.check_audio(path)
        whole = audio.read_audio(path)
        assert facts.valid and whole.valid and facts.frames == len(whole.samples) > 16000
        print("VBR MP3 header/decoded frames", audio.read_audio_header(path).frames, facts.frames)
        first = (facts.frames - 16000) // 2
        for current in (None, cache, cache):
            x, lengths = audio.load_batch([path], 16000, clip_mode="centre", max_samples=16000,
                                          clip_cache=current)
            assert lengths == [16000]
            np.testing.assert_array_equal(x.to_numpy()[0, :, 0], whole.samples[first:first + 16000])
        # An inaccurate MPEG length must redraw every requested interval.
        for current in (None, cache):
            options = dict(clip_mode="random", max_samples=16000, training=True, draw_round=21)
            rows = [51, 19, 51, 290]
            samples = audio.load_batch([path] * len(rows), 16000, row_ids=rows, clip_cache=current, **options)[0]
            for i, row in enumerate(rows):
                expected = audio.load_batch([path], 16000, row_ids=[row], **options)[0]
                np.testing.assert_array_equal(samples.to_numpy()[i], expected.to_numpy()[0])


def check_mixed_draws(cx, folder):
    audio = cx.AudioProcessing
    # Nonconsecutive equal paths must preserve their original row IDs. A
    # single malformed source still fails the entire batch.
    paths = [folder / "source.opus", folder / "source.ogg", folder / "source.opus",
             folder / "source.flac", folder / "source.ogg"]
    rows = [88, 700, 503, 1, 42]
    opts = dict(clip_mode="random", max_samples=8301, training=True, draw_round=11, feature="mel",
                n_fft=256, hop_length=80, n_mels=24, scale="log")
    reference = [audio.load_batch([p], 16000, row_ids=[r], **opts) for p, r in zip(paths, rows)]
    cache = cx.AudioClipCache(max_bytes=512 * 1024)
    for current in (None, cache, cache):
        x, lengths = audio.load_batch(paths, 16000, row_ids=rows, clip_cache=current, **opts)
        assert lengths == [item[1][0] for item in reference]
        expected = np.concatenate([item[0].to_numpy() for item in reference])
        np.testing.assert_allclose(x.to_numpy(), expected, atol=3e-5, rtol=2e-5)
    assert 0 < cache.bytes_used <= 512 * 1024
    bad = folder / "corrupt.ogg"
    bad.write_bytes((folder / "source.ogg").read_bytes())
    audio.load_batch([bad], 16000, row_ids=[1], clip_cache=cache, **opts)
    bad.write_bytes(b"not a recording")
    try:
        audio.load_batch([bad, bad], 16000, row_ids=[1, 2], clip_cache=cache, **opts)
    except (ValueError, RuntimeError) as error:
        assert bad.name in str(error), str(error)
    else:
        raise AssertionError("corrupt repeated file was accepted")
    # The capped output alone exceeds signed device indices. No decode
    # should be attempted, even if the first repeated path is invalid.
    try:
        audio.load_batch([bad, bad], 16000, clip_mode="centre", max_samples=1 << 30)
    except OverflowError as error:
        assert "device index" in str(error), str(error)
    else:
        raise AssertionError("oversized repeated crop was accepted")
    print("Mixed nonadjacent paths, Mel, invalidation, corrupt rows and overflow passed")


def check(cx, folder, ext, encoder, rate):
    path = folder / ("source." + ext)
    data = np.random.default_rng(65).integers(-15000, 15000, rate * 17 + 17, dtype="<i2")
    subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-f", "s16le", "-ar", str(rate),
                    "-ac", "1", "-i", "-", "-threads", "1", "-c:a", encoder, str(path)],
                   input=data.tobytes(), check=True)
    audio = cx.AudioProcessing
    header = audio.read_audio_header(path)
    facts = audio.check_audio(path)
    assert header.valid and facts.valid and header.sample_rate == facts.sample_rate == rate
    assert header.channels == facts.channels == 1
    raw, lengths = audio.load_batch([path], rate)
    whole = raw.to_numpy()[0, :, 0]
    n = len(whole)
    assert lengths == [facts.frames] == [n] and whole.dtype == np.float32
    if ext == "flac":
        np.testing.assert_array_equal(whole, data / 32768)
    for pos in (0, 51, 1287, n // 2, n - 239):
        part = audio.read_audio(path, pos, 1601, rate)
        assert part.valid, part.error_message
        np.testing.assert_array_equal(part.samples, whole[pos:pos + 1601])
    assert not audio.read_audio(path, n + 1, 1, rate).valid

    cache = cx.AudioClipCache(max_bytes=8 * 1024 * 1024)
    decoded = audio.load_batch([path], 16000)[0].to_numpy()[0, :, 0]
    check_windows(cx, path, decoded, ext != "flac")
    check_grouped_draws(cx, path, decoded, ext != "flac")
    # A probe past EOF or spare vector capacity must not turn a fitting
    # recording into a cache miss on every change in crop position.
    if header.frames == n:
        tight = cx.AudioClipCache(max_bytes=n * 4)
        for draw in (1, 2):
            kwargs = dict(clip_mode="random", training=True, max_samples=16001,
                          draw_round=draw, row_ids=[13])
            actual = audio.load_batch([path], 16000, clip_cache=tight, **kwargs)[0]
            plain = audio.load_batch([path], 16000, **kwargs)[0]
            np.testing.assert_allclose(actual.to_numpy(), plain.to_numpy(), atol=2e-6, rtol=1e-5)
            assert tight.bytes_used == n * 4
    first = (len(decoded) - 16000) // 2
    expected = decoded[first:first + 16000]
    medians = []
    for current in (None, cache):
        times = []
        for _ in range(8):
            start = time.perf_counter()
            y, real = audio.load_batch([path], 16000, clip_mode="centre", max_samples=16000,
                                       clip_cache=current)
            output = y.to_numpy()[0, :, 0]
            times.append((time.perf_counter() - start) * 1000)
            assert real == [16000]
            np.testing.assert_allclose(output, expected, atol=2e-6, rtol=1e-5)
        medians.append(round(statistics.median(times[1:]), 3))
    assert n * 4 <= cache.bytes_used <= 8 * 1024 * 1024
    previous = None
    for draw in (35, 36):
        opts = dict(clip_mode="random", training=True, draw_round=draw,
                    max_samples=8123, row_ids=[309, 778])
        plain = audio.load_batch([path, path], 16000, **opts)[0].to_numpy()
        cached = audio.load_batch([path, path], 16000, clip_cache=cache, **opts)[0].to_numpy()
        np.testing.assert_allclose(cached, plain, atol=2e-6, rtol=1e-5)
        if previous is not None:
            assert not np.array_equal(previous, cached)
        previous = cached
    source = dict(recorded_noise_probability=1, draw_round=451, clip_mode="head", max_samples=12931)
    dry = folder / "voice.wav"
    with wave.open(str(dry), "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", ""))
        wav.writeframes(np.random.default_rng(25).integers(-6000, 6000, 16000, dtype="<i2").tobytes())

    def mix(mode):
        bank = cx.AudioRecordings([path], 16000, storage=mode)
        return audio.load_batch([dry], 16000, noise_bank=bank, **source)[0].to_numpy()
    np.testing.assert_allclose(mix("stream"), mix("device"), atol=5e-6, rtol=2e-5)
    print(ext, "frames", n, "centre ms uncached/cached", medians, "bytes", cache.bytes_used, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", required=True, type=Path)
    parser.add_argument("--backend", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--dll-dir", action="append", type=Path, default=[])
    args = parser.parse_args()
    dirs = [str(p.resolve()) for p in (args.runtime, *args.dll_dir)]
    os.environ["PATH"] = os.pathsep.join([*dirs, os.environ["PATH"]])
    os.environ["AF_BACKEND"] = args.backend
    if os.name == "nt":
        handles = [os.add_dll_directory(p) for p in dirs]
    sys.path.insert(0, dirs[0])
    import pycyxwiz as cx

    device = cx.Device(getattr(cx.DeviceType, args.backend.upper()), 0)
    activation = device.activate_exact(True)
    if not (activation.success and activation.execution_validated and device.is_active()):
        raise RuntimeError(activation.message)
    print("Validated device", device.get_type(), device.get_info().name, cx.__file__)
    with tempfile.TemporaryDirectory() as folder:
        for ext, encoder, rate in (("flac", "flac", 16000), ("ogg", "libvorbis", 16000),
                                   ("mp3", "libmp3lame", 16000), ("opus", "libopus", 48000)):
            check(cx, Path(folder), ext, encoder, rate)
        check_estimated_length(cx, Path(folder))
        check_channel_mix(cx, Path(folder))
        check_mixed_draws(cx, Path(folder))
    assert device.is_active()
    print("PASS")


if __name__ == "__main__":
    main()
