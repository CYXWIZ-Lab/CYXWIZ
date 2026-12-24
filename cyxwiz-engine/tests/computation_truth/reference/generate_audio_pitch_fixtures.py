"""The straight-loop reference for the Engine's pitch measurement
(audio::MeasurePitch, cyxwiz/audio_dsp.h).

YIN (A. de Cheveigne and H. Kawahara, "YIN, a fundamental frequency estimator
for speech and music", J. Acoust. Soc. Am. 111(4), 2002), written as the
paper's sums, one loop per sum, in Python's float64, so it can be read against
the paper:

  equation 6  d(t)  = sum over j < W of (x[j] - x[j + t])^2
  equation 8  d'(t) = 1 at t = 0, else d(t) / ((1 / t) (d(1) + ... + d(t)))
  step 4      the smallest t with a local minimum of d' under the threshold
  step 5      the minimum's depth from a parabola through d', its place from
              a parabola through d

The Engine's choices around it: W is two periods of the lowest pitch; the lags
go from floor(rate / f_max) to ceil(rate / f_min); a frame is placed so that
the pairs of the middle lag lie around the sample the mel spectrogram's frame
is centred on; samples outside the clip are 0; no minimum under the threshold,
or a frame more than 50 dB under the clip's loudest, is 0 Hz (the energy is
that of the frame around its mean).

The samples are 16-bit integers (value / 32768), so float32 holds them exactly.
A frame whose decision float32 may take the other way (a depth within 1e-3 of
the threshold, an energy within 1 % of the 50 dB bound) is listed in
`undecided`; few may be.

    python generate_audio_pitch_fixtures.py      (Python 3.8 or later, nothing to install)
"""

import json
import math
import random
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "fixtures" / "audio_pitch_reference.json"


def frame_count(samples, n_fft, hop, center):
    pad = n_fft // 2 if center else 0
    if (center and samples <= pad) or samples + 2 * pad < n_fft:
        return 0
    return 1 + (samples + 2 * pad - n_fft) // hop


def measure_frame(x, start, shortest, longest, window, threshold):
    """(period or None, energy, whether float32 may decide otherwise)."""
    length = window + longest + 1
    frame = [x[i] if 0 <= i < len(x) else 0.0 for i in range(start, start + length)]
    mean = math.fsum(frame) / length
    energy = math.fsum((v - mean) * (v - mean) for v in frame)

    difference = [0.0] * (longest + 2)
    for t in range(1, longest + 2):
        total = 0.0
        for j in range(window):
            step = frame[j] - frame[j + t]
            total += step * step
        difference[t] = total

    normalized = [1.0] * (longest + 2)
    running = 0.0
    for t in range(1, longest + 2):
        running += difference[t]
        if running > 0.0:
            normalized[t] = difference[t] / (running / t)

    unsure = False
    for t in range(shortest, longest + 1):
        left, here, right = normalized[t - 1], normalized[t], normalized[t + 1]
        if not (here < left and here <= right):
            continue
        depth = here - (left - right) ** 2 / (8.0 * (left - 2.0 * here + right))
        unsure = unsure or abs(depth - threshold) < 1e-3
        if depth < threshold:
            left, here, right = difference[t - 1], difference[t], difference[t + 1]
            bend = left - 2.0 * here + right
            shift = min(1.0, max(-1.0, 0.5 * (left - right) / bend)) if bend > 0.0 else 0.0
            return t + shift, energy, unsure
    return None, energy, unsure


def measure(x, rate, n_fft, hop, center, f_min, f_max, threshold):
    shortest = max(2, math.floor(rate / f_max))
    longest = math.ceil(rate / f_min)
    window = 2 * longest
    lead = (2 * window + shortest + longest) // 4
    first = 0 if center else n_fft // 2
    frames = [measure_frame(x, first + j * hop - lead, shortest, longest, window, threshold)
              for j in range(frame_count(len(x), n_fft, hop, center))]
    loudest = max(energy for _, energy, _ in frames)
    hz, undecided = [], []
    for j, (period, energy, unsure) in enumerate(frames):
        silent = energy == 0.0 or energy < 1e-5 * loudest
        hz.append(0.0 if silent or period is None else rate / period)
        if (unsure and not silent) or (loudest > 0.0 and abs(energy / (1e-5 * loudest) - 1.0) < 0.01):
            undecided.append(j)
    return hz, undecided


def tone(rate, count, hz, sizes=(1.0, 0.5, 0.33, 0.25, 0.2), size=0.2):
    return [size * sum(a * math.sin(2.0 * math.pi * hz * k * i / rate + 0.7 * k) for k, a in enumerate(sizes, 1))
            for i in range(count)]


def glide(rate, count, start, slope, size=0.2):
    return [size * sum(a * math.sin(2.0 * math.pi * k * (start + 0.5 * slope * i / rate) * i / rate)
                       for k, a in enumerate((1.0, 0.5, 0.33), 1)) for i in range(count)]


def case(name, x, rate, n_fft, hop, center=True, f_min=65.0, f_max=600.0, threshold=0.15):
    samples = [max(-32768, min(32767, int(math.floor(v * 32768.0 + 0.5)))) for v in x]
    hz, undecided = measure([v / 32768.0 for v in samples], rate, n_fft, hop, center, f_min, f_max, threshold)
    assert len(undecided) <= max(1, len(hz) // 20), name + ": too many frames near a bound, change the signal"
    voiced = sum(1 for v in hz if v > 0.0)
    print(f"{name}: {len(hz)} frames, {voiced} voiced, {len(undecided)} undecided"
          + (f", {min(v for v in hz if v > 0.0):.2f} to {max(hz):.2f} Hz" if voiced else ""))
    return {"name": name, "sample_rate": rate, "n_fft": n_fft, "hop": hop, "center": center, "f_min": f_min,
            "f_max": f_max, "threshold": threshold, "samples": samples, "hz": [round(v, 9) for v in hz],
            "undecided": undecided}


def main():
    rng = random.Random(25202)
    noise = lambda count, size: [size * (2.0 * rng.random() - 1.0) for _ in range(count)]
    add = lambda a, b: [u + v for u, v in zip(a, b)]
    # A random walk pulled back to 0: rough, wandering frames, some of which
    # repeat by chance.
    walk, at = [], 0.0
    for _ in range(2400):
        at = 0.97 * at + 0.05 * (2.0 * rng.random() - 1.0)
        walk.append(at)
    vibrato, turn = [], 0.0
    for i in range(3200):
        turn += (180.0 + 25.0 * math.sin(2.0 * math.pi * 6.0 * i / 8000)) / 8000
        vibrato.append(0.2 * sum(a * math.sin(2.0 * math.pi * k * turn) for k, a in ((1, 0.4), (2, 1.0), (3, 0.6))))
    cases = [
        case("tone", tone(8000, 2400, 217.3), 8000, 512, 128),
        case("tone_no_center", tone(8000, 2400, 217.3), 8000, 512, 128, center=False),
        case("tone_noise", add(tone(8000, 2800, 143.0), noise(2800, 0.12)), 8000, 400, 150),
        case("vibrato", vibrato, 8000, 512, 128),
        case("glide", glide(8000, 3200, 90.0, 300.0), 8000, 512, 200),
        case("noise", noise(2400, 0.3), 8000, 512, 128),
        case("noise_loose", noise(2400, 0.3), 8000, 512, 128, threshold=0.85),
        case("walk", walk, 8000, 512, 100, threshold=0.75),
        case("silence", [0.0] * 1600, 8000, 512, 128),
        case("offset", [v + 0.4 for v in tone(8000, 1600, 301.0, size=0.05)], 8000, 512, 128),
        case("ends", [0.0] * 1500 + tone(8000, 1500, 251.0) + [0.0] * 1500, 8000, 512, 128),
        case("quiet_after_loud", tone(8000, 1600, 190.0, size=0.4) + tone(8000, 1600, 120.0, size=0.0009)
             + tone(8000, 1600, 120.0, size=0.004), 8000, 512, 128),
        case("lowest", tone(8000, 2400, 65.3), 8000, 512, 128),
        case("highest", tone(8000, 1600, 597.0, (1.0, 0.4, 0.2)), 8000, 512, 128),
        case("below_range", tone(8000, 2400, 50.0, (1.0,)), 8000, 512, 128),
        case("short_periods", tone(8000, 1600, 1433.0, (1.0, 0.1, 0.25), 0.25), 8000, 256, 128, f_min=250.0,
             f_max=2000.0),
        case("rate_22050", tone(22050, 6000, 205.0), 22050, 1024, 256),
        case("one_frame", tone(8000, 300, 330.0), 8000, 512, 512),
    ]
    OUT.write_text(json.dumps({"schema_version": 1, "cases": cases}) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {OUT.name} ({len(cases)} cases, {OUT.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
