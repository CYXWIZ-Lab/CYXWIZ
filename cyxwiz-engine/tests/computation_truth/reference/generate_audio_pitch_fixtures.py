"""The straight-loop reference for the Engine's pitch measurement
(audio::MeasurePitch, cyxwiz/audio_dsp.h), in Python's float64, one loop per
sum, so it can be read against the papers.

Each frame, by YIN (A. de Cheveigne and H. Kawahara, "YIN, a fundamental
frequency estimator for speech and music", J. Acoust. Soc. Am. 111(4), 2002):

  equation 6  d(t)  = sum over j < W of (x[j] - x[j + t])^2
  equation 8  d'(t) = 1 at t = 0, else d(t) / ((1 / t) (d(1) + ... + d(t)))
  step 5      a local minimum's depth from a parabola through d', its place
              from a parabola through d

Then one path over the whole clip in place of YIN's step 4 (the first minimum
under a threshold), as in P. Boersma's tracker (Proc. Inst. Phonetic Sciences
17, 1993). Each frame is in one of five states: unvoiced, or one of its four
cheapest minima. The path with the least sum wins, by the recurrence

  Q(0, s) = cost(0, s)
  Q(j, s) = cost(j, s) + min over r of (Q(j - 1, r) + change(r, s))

  cost    unvoiced: the threshold. A minimum: max(depth, DEEP) +
          PER_OCTAVE log2(t / the shortest lag)
  change  between voiced and unvoiced: VOICING. Between two periods: JUMP a
          whole octave, in proportion. Both times 16 ms / the frames' distance
  ties    the state of the lower number: unvoiced is 0, then the minima from
          the cheapest

The Engine's choices around YIN: W is two periods of the lowest pitch; the lags
go from floor(rate / f_max) to ceil(rate / f_min); a frame is placed so that
the pairs of the middle lag lie around the sample the mel spectrogram's frame
is centred on; samples outside the clip are 0; a frame more than 50 dB under
the clip's loudest (the energy around its mean) can only be unvoiced. Unvoiced
is 0 Hz.

The samples are 16-bit integers (value / 32768), so float32 holds them exactly.
A frame where a path through another state costs less than 1e-4 more is listed
in `undecided`: float32 may take it. Few may be.

    python generate_audio_pitch_fixtures.py      (Python 3.8 or later, nothing to install)
"""

import json
import math
import random
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "fixtures" / "audio_pitch_reference.json"

CANDIDATES, DEEP, PER_OCTAVE, JUMP, VOICING, FRAME_SECONDS = 4, 0.15, 0.02, 0.35, 0.15, 0.016


def frame_count(samples, n_fft, hop, center):
    pad = n_fft // 2 if center else 0
    if (center and samples <= pad) or samples + 2 * pad < n_fft:
        return 0
    return 1 + (samples + 2 * pad - n_fft) // hop


def measure_frame(x, start, shortest, longest, window):
    """The frame's cheapest minima as (cost, period), and its energy."""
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

    minima = []
    for t in range(shortest, longest + 1):
        left, here, right = normalized[t - 1], normalized[t], normalized[t + 1]
        if not (here < left and here <= right):
            continue
        depth = here - (left - right) ** 2 / (8.0 * (left - 2.0 * here + right))
        left, here, right = difference[t - 1], difference[t], difference[t + 1]
        bend = left - 2.0 * here + right
        shift = min(1.0, max(-1.0, 0.5 * (left - right) / bend)) if bend > 0.0 else 0.0
        minima.append((max(depth, DEEP) + PER_OCTAVE * math.log2(t / shortest), t + shift))
    return sorted(minima)[:CANDIDATES], energy


def best_path(states, step_scale):
    """states[j]: frame j's states as (cost, period or None). The period per
    frame on the best path, and the frames where another state is as good."""
    def change(a, b):
        if a is None or b is None:
            return 0.0 if a is b else VOICING * step_scale
        return JUMP * step_scale * abs(math.log2(a / b))

    ahead, back = [[cost for cost, _ in states[0]]], []
    for before, now in zip(states, states[1:]):
        costs, origins = [], []
        for cost, period in now:
            best, origin = math.inf, 0
            for r, (_, previous) in enumerate(before):
                through = ahead[-1][r] + change(previous, period)
                if through < best:
                    best, origin = through, r
            costs.append(best + cost)
            origins.append(origin)
        ahead.append(costs)
        back.append(origins)

    # The least cost of the frames after j, from each state: only to see how
    # sure each choice is.
    behind = [[0.0] * len(states[-1])]
    for now, after in zip(reversed(states[:-1]), reversed(states[1:])):
        behind.append([min(change(period, later) + cost + rest for (cost, later), rest in zip(after, behind[-1]))
                       for _, period in now])
    behind.reverse()

    state = ahead[-1].index(min(ahead[-1]))
    chosen = [state]
    for origins in reversed(back):
        state = origins[state]
        chosen.append(state)
    chosen.reverse()
    undecided = []
    for j, state in enumerate(chosen):
        through = [a + b for a, b in zip(ahead[j], behind[j])]
        if any(r != state and value < through[state] + 1e-4 for r, value in enumerate(through)):
            undecided.append(j)
    return [states[j][state][1] for j, state in enumerate(chosen)], undecided


def measure(x, rate, n_fft, hop, center, f_min, f_max, threshold):
    shortest = max(2, math.floor(rate / f_max))
    longest = math.ceil(rate / f_min)
    window = 2 * longest
    lead = (2 * window + shortest + longest) // 4
    first = 0 if center else n_fft // 2
    frames = [measure_frame(x, first + j * hop - lead, shortest, longest, window)
              for j in range(frame_count(len(x), n_fft, hop, center))]
    loudest = max(energy for _, energy in frames)
    states = []
    for minima, energy in frames:
        assert loudest == 0.0 or abs(energy / (1e-5 * loudest) - 1.0) > 1e-4, "a frame lies on the 50 dB bound"
        heard = energy > 0.0 and energy >= 1e-5 * loudest
        states.append([(threshold, None)] + (minima if heard else []))
    periods, undecided = best_path(states, FRAME_SECONDS * rate / hop)
    return [0.0 if period is None else rate / period for period in periods], undecided


def tone(rate, count, hz, sizes=(1.0, 0.5, 0.33, 0.25, 0.2), size=0.2):
    return [size * sum(a * math.sin(2.0 * math.pi * hz * k * i / rate + 0.7 * k) for k, a in enumerate(sizes, 1))
            for i in range(count)]


def glide(rate, count, start, slope, size=0.2):
    return [size * sum(a * math.sin(2.0 * math.pi * k * (start + 0.5 * slope * i / rate) * i / rate)
                       for k, a in enumerate((1.0, 0.5, 0.33), 1)) for i in range(count)]


def case(name, x, rate, n_fft, hop, center=True, f_min=65.0, f_max=600.0, threshold=0.3):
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
        case("noise_loose", noise(2400, 0.3), 8000, 512, 128, threshold=0.97),
        case("walk", walk, 8000, 512, 100, threshold=0.9),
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
        # The way up is the hard one: 300 Hz also repeats every 1/150 s.
        case("octave_up", tone(8000, 1600, 150.0) + tone(8000, 3200, 300.0), 8000, 512, 128),
        # Too short to follow, whatever the hop: changes are priced per second.
        case("octave_up_short", tone(8000, 1600, 150.0) + tone(8000, 1900, 300.0), 8000, 512, 64),
        case("octave_down", tone(8000, 2400, 300.0) + tone(8000, 1600, 150.0), 8000, 512, 64),
        # A change between frames far apart costs less.
        case("ends_voiced", tone(8000, 1500, 200.0) + [0.0] * 900 + tone(8000, 1500, 280.0), 8000, 512, 400),
        case("rate_22050", tone(22050, 6000, 205.0), 22050, 1024, 256),
        case("one_frame", tone(8000, 300, 330.0), 8000, 512, 512),
    ]
    OUT.write_text(json.dumps({"schema_version": 1, "cases": cases}) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {OUT.name} ({len(cases)} cases, {OUT.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
