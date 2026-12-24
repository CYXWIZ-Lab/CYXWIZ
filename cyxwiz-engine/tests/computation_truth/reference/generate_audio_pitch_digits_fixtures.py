"""An independent tracker's pitch on real speech, for audio::MeasurePitch
(cyxwiz/audio_dsp.h): librosa's pYIN (librosa.pyin, its defaults but the range
and the frames) over the 400 clips of examples/datasets/spoken_digits, 8 kHz.

pYIN (Mauch and Dixon, 2014) searches a path over all frames of a clip with a
hidden Markov model; MeasurePitch decides each frame on its own. So the two
are not to agree exactly: the test bounds how often they differ.

The frames are centred, 128 samples apart, 512 long, 65 to 600 Hz. Stored per
clip: pYIN's Hz per frame (one decimal), 0 where it calls the frame unvoiced.

    python generate_audio_pitch_digits_fixtures.py [--score]    (in an environment with librosa)

--score also compares the straight loops of generate_audio_pitch_fixtures.py
with pYIN, as the test does with the Engine (a few minutes).
"""

import csv
import json
import sys
import wave
from pathlib import Path

import librosa
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "fixtures" / "audio_pitch_digits_librosa.json"
CLIPS = HERE.parents[3] / "examples" / "datasets" / "spoken_digits"
RATE, N_FFT, HOP, F_MIN, F_MAX = 8000, 512, 128, 65.0, 600.0


def read(path):
    with wave.open(str(path)) as f:
        assert (f.getframerate(), f.getnchannels(), f.getsampwidth()) == (RATE, 1, 2), path
        return np.frombuffer(f.readframes(f.getnframes()), "<i2") / 32768.0


def score(clips):
    from generate_audio_pitch_fixtures import measure
    frames = both = far = voicing = 0
    for clip in clips:
        hz, _ = measure(read(CLIPS / clip["file"]).tolist(), RATE, N_FFT, HOP, True, F_MIN, F_MAX, 0.15)
        assert len(hz) == len(clip["hz"])
        for ours, theirs in zip(hz, clip["hz"]):
            frames += 1
            voicing += (ours > 0) != (theirs > 0)
            if ours > 0 and theirs > 0:
                both += 1
                far += abs(ours / theirs - 1) > 0.2
    print(f"straight loops: {frames} frames, {both} voiced by both, {100 * far / both:.2f} % of them more than 20 % apart, "
          f"voicing differs on {100 * voicing / frames:.2f} % of all frames")


def main():
    with open(CLIPS / "utterances.csv", encoding="utf-8", newline="") as f:
        files = [row["file"] for row in csv.DictReader(f)]
    clips = []
    for name in files:
        f0, voiced, _ = librosa.pyin(read(CLIPS / name), fmin=F_MIN, fmax=F_MAX, sr=RATE, frame_length=N_FFT, hop_length=HOP)
        clips.append({"file": name, "hz": [round(float(v), 1) if on else 0 for v, on in zip(f0, voiced)]})
    OUT.write_text(json.dumps({"schema_version": 1, "librosa_version": librosa.__version__, "sample_rate": RATE,
                               "n_fft": N_FFT, "hop": HOP, "f_min": F_MIN, "f_max": F_MAX, "clips": clips},
                              separators=(",", ":")) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {OUT.name}: {len(clips)} clips, {OUT.stat().st_size // 1024} KB")
    if "--score" in sys.argv[1:]:
        score(clips)


if __name__ == "__main__":
    main()
