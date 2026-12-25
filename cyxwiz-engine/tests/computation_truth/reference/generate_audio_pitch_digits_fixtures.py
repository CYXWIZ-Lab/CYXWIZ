"""An independent tracker's pitch on real speech, for audio::MeasurePitch
(cyxwiz/audio_dsp.h): librosa's pYIN (librosa.pyin, its defaults but the range
and the frames) over the 400 clips of examples/datasets/spoken_digits, 8 kHz.

pYIN (Mauch and Dixon, 2014) searches a path over all frames of a clip with a
hidden Markov model; MeasurePitch searches one too, over other candidates and
with other costs. So the two are not to agree exactly: the test bounds how
often they differ.

The frames are centred, 128 samples apart, 512 long, 65 to 600 Hz. Stored per
clip: pYIN's Hz per frame (one decimal), 0 where it calls the frame unvoiced,
and its voiced probability per frame (three decimals).

    python generate_audio_pitch_digits_fixtures.py [--score]    (in an environment with librosa)

The judgement, as the test makes it: frames pYIN flags voiced with a
probability of 0.5 or more are surely voiced, those it flags unvoiced surely
unvoiced, and the rest unclear, not judged for voicing. The costs of the
Engine's path were chosen on two of the four speakers (TUNED); the other two
were held out.

--score makes that judgement of the straight loops of
generate_audio_pitch_fixtures.py, without the Engine (a few minutes).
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
TUNED = ["jackson", "lucas"]


def read(path):
    with wave.open(str(path)) as f:
        assert (f.getframerate(), f.getnchannels(), f.getsampwidth()) == (RATE, 1, 2), path
        return np.frombuffer(f.readframes(f.getnframes()), "<i2") / 32768.0


def score(clips):
    from generate_audio_pitch_fixtures import measure
    rows = {}
    for clip in clips:
        hz, _ = measure(read(CLIPS / clip["file"]).tolist(), RATE, N_FFT, HOP, True, F_MIN, F_MAX, 0.3)
        assert len(hz) == len(clip["hz"])
        speaker = clip["file"].split("_")[1]
        rows.setdefault(speaker, []).extend(zip(hz, clip["hz"], clip["voiced_probability"]))
    groups = [(name, [name]) for name in sorted(rows)]
    groups += [("tuned", TUNED), ("held out", [name for name in rows if name not in TUNED]), ("all", list(rows))]
    for name, speakers in groups:
        frames = [frame for speaker in speakers for frame in rows[speaker]]
        both = [(ours, theirs) for ours, theirs, _ in frames if ours > 0 and theirs > 0]
        far = sum(abs(ours / theirs - 1) > 0.2 for ours, theirs in both)
        voiced = [ours > 0 for ours, theirs, sure in frames if theirs > 0 and sure >= 0.5]
        unvoiced = [ours > 0 for ours, theirs, _ in frames if theirs == 0]
        unclear = [ours > 0 for ours, theirs, sure in frames if theirs > 0 and sure < 0.5]
        missed, false = voiced.count(False), unvoiced.count(True)
        print(f"{name}: {far} of {len(both)} far apart ({100 * far / len(both):.2f} %); wrong voicing "
              f"{100 * (missed + false) / (len(voiced) + len(unvoiced)):.2f} %: {missed} of {len(voiced)} surely voiced "
              f"({100 * missed / len(voiced):.2f} %), {false} of {len(unvoiced)} surely unvoiced "
              f"({100 * false / len(unvoiced):.2f} %); {len(unclear)} unclear, {sum(unclear)} of them voiced here")


def main():
    with open(CLIPS / "utterances.csv", encoding="utf-8", newline="") as f:
        files = [row["file"] for row in csv.DictReader(f)]
    clips = []
    for name in files:
        f0, voiced, sure = librosa.pyin(read(CLIPS / name), fmin=F_MIN, fmax=F_MAX, sr=RATE, frame_length=N_FFT, hop_length=HOP)
        clips.append({"file": name, "hz": [round(float(v), 1) if on else 0 for v, on in zip(f0, voiced)],
                      "voiced_probability": [round(float(p), 3) for p in sure]})
    OUT.write_text(json.dumps({"schema_version": 1, "librosa_version": librosa.__version__, "sample_rate": RATE,
                               "n_fft": N_FFT, "hop": HOP, "f_min": F_MIN, "f_max": F_MAX, "clips": clips},
                              separators=(",", ":")) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {OUT.name}: {len(clips)} clips, {OUT.stat().st_size // 1024} KB")
    if "--score" in sys.argv[1:]:
        score(clips)


if __name__ == "__main__":
    main()
