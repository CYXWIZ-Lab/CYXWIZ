#!/usr/bin/env python3
"""Level 3 oracle fixture for a paired speech source (TOFIX251 251.11, the
batches 251.12): what the Engine must make of a pipe file of recordings with
their transcripts, worked out in Python without the Engine (the csv module,
numpy, scipy for the WAV files, torchaudio for the Mel targets).

The source, written here under fixtures/data_parity/speech/: 12 mono 16-bit
WAV files at 8 kHz of different lengths, 4 speakers of 3 recordings each,
and metadata.csv ("file|text|speaker|durations", pipe, a header, quotes as
the csv module writes them: one transcript holds a quote, one the
delimiter's neighbour, the comma; every speaker says one character no other
does). The durations give each character Mel frames that add up to the
recording's frames, except three rows: one a frame short, one two frames
over, one a frame over with a last character of 0 frames (the frame comes
off the one before it).

Worked out:
  - the rows as the csv module reads them (delimiter |, quote "), each text
    trimmed;
  - the split with each speaker's rows in one part: the grouped split
    (generate_grouped_split_fixtures.grouped_split), the speakers numbered by
    name, shares 0.5 / 0.25 / 0.25, shuffled, seed 7;
  - the character vocabulary of the Train rows' texts in lower case (Python's
    str.lower on these texts maps each character to one): every character,
    by count (most first), then by character, after [PAD] [UNK] [BOS] [EOS];
  - every row's ids (offsets and values, the Arrow list<int32> layout), a
    character the Train rows lack as [UNK] (1), counted per part;
  - the speaker map: the Train rows' speakers by name, each row's id (-1: a
    speaker without Train rows);
  - the Mel targets: torchaudio.transforms.MelSpectrogram(n_fft 256, hop 64,
    40 mels; periodic Hann, centred, reflect padding, power 2, HTK scale, no
    norm) then AmplitudeToDB(power, top_db 80) on each clip alone (int16 /
    32768), [frames, mels] row-major, each clip's own frames. Each speaker's
    second recording ends in digital silence, so top_db holds its last frames
    at the clip's largest - 80. Compared within 1e-4 of the largest |value|;
  - the durations fitted to each recording's frames (FitSpeechDurations: within
    2 frames, the difference on the last character, what it cannot give taken
    from the ones before it);
  - Normalize per bin: the mean and population std of each Mel bin over the
    Train rows' real frames, in float64 (a std of 0 read as 1);
  - the batches of RecordingsBatcher, batch size 4: the Train rows of epochs 1 and
    2 in order (std::mt19937 seeded with TrainingEpochSeed(dataloader seed 11,
    epoch), Fisher-Yates from the back: portable_random.py), Validation and
    Test in set order; each batch's rows, `last`, text ids padded with 0 to
    its longest text and their lengths, speaker ids (-1 for a speaker without
    Train rows), fitted durations padded with 0, and each row's own frames.
    Twice: without drop-last (Train ends in a batch of 2) and with it on
    Train (the batch of 2 left out, the batch of 4 the last).

test_paired_speech_source reads it: TestAgainstPython loads the file as a
paired speech Data Input, splits it, fits and encodes, and prepares the Mel
set (Features, Whole) through PrepareAudioSet; TestBatchesAgainstPython reads
the batches of RecordingsBatcher (durations from the column, Normalize per bin)
field by field. test_oracle_data's speech replay reads the same file.

    <torchaudio venv>/Scripts/python generate_speech_parity_fixtures.py
(the venv: computation_truth/README.md, "Audio DSP against torchaudio")
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

from generate_data_parity_fixtures import training_epoch_seed
from generate_grouped_split_fixtures import grouped_split
from portable_random import MT19937, shuffle

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures"
SPEECH_DIR = FIXTURES / "data_parity" / "speech"
OUTPUT = FIXTURES / "data_parity_speech.json"

RATE, N_FFT, HOP, N_MELS, TOP_DB = 8000, 256, 64, 40, 80.0
SPLIT = {"train": 0.5, "val": 0.25, "test": 0.25, "shuffle": True, "seed": 7}
SPECIALS = ["[PAD]", "[UNK]", "[BOS]", "[EOS]"]
LOADER_SEED, BATCH_SIZE, EPOCHS = 11, 4, 2
TOLERANCE = 2  # kSpeechDurationsTolerance

# Each speaker's three transcripts; every speaker has a character of its own
# (a, o, c, n with a mark), so whatever parts the speakers land in, the
# Validation and Test texts hold characters the Train rows do not.
SPEAKERS = {
    "anna": ["The cat sät down.", "  Anna said \"hello\" twice ", "No, not ägain"],
    "ben": ["A døg ran far.", "Ben, then BEN again", "Straße at noon"],
    "cara": ["Façade of the hall", "Cara counts: one, two", "THE END"],
    "dan": ["Mañana we go", "Dan sat; Dan ran", "café au lait"],
}


def frames_of(samples: int) -> int:
    """Mel frames of a centred STFT: one per hop, and one more."""
    return 1 + samples // HOP


def durations_of(text: str, frames: int, row: int) -> list[int]:
    """Frames per character adding up to `frames` (the first ones one more
    while frames are left over), then the row's own fault."""
    n = len(text)
    durations = [frames // n + (1 if i < frames % n else 0) for i in range(n)]
    if row == 0:
        durations[-1] -= 1  # a frame short: the last character takes it
    elif row == 4:
        durations[-1] += 2  # two frames over
    elif row == 7:
        durations[-2] += durations[-1] + 1  # a frame over, the last character 0
        durations[-1] = 0
    return durations


def fit_durations(durations: list[int], frames: int) -> list[int] | None:
    """FitSpeechDurations (paired_speech_text.cpp)."""
    difference = frames - sum(durations)
    if abs(difference) > TOLERANCE:
        return None
    out = list(durations)
    if difference == 0:
        return out
    if difference > 0:
        out[-1] += difference
        return out
    excess = -difference
    for i in range(len(out) - 1, -1, -1):
        taken = min(excess, out[i])
        out[i] -= taken
        excess -= taken
    return out


def write_source() -> list[dict]:
    from scipy.io import wavfile

    noise = np.random.default_rng(25111)
    rows = []
    (SPEECH_DIR / "wavs").mkdir(parents=True, exist_ok=True)
    for s, (speaker, texts) in enumerate(SPEAKERS.items()):
        for k, text in enumerate(texts):
            n = 1200 + 400 * ((s + 2 * k) % 5)  # 0.15 to 0.35 s
            t = np.arange(n) / RATE
            f0 = 140.0 + 60.0 * s + 25.0 * k
            wave = 0.35 * np.sin(2 * np.pi * f0 * t) + 0.1 * np.sin(2 * np.pi * 4 * f0 * t)
            wave *= np.hanning(n) * 0.8 + 0.2
            wave += 0.01 * noise.standard_normal(n)
            pcm = np.round(wave * 32767).astype(np.int16)
            if k == 1:
                pcm[-640:] = 0  # digital silence: its frames are held at the clip's largest - top_db
            name = f"wavs/{speaker}_{k}.wav"
            wavfile.write(SPEECH_DIR / name, RATE, pcm)
            durations = durations_of(text.strip(" \t\r\n"), frames_of(n), len(rows))
            rows.append({"file": name, "text": text, "speaker": speaker, "pcm": pcm, "durations": durations})
    with open(SPEECH_DIR / "metadata.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="|", quotechar='"', lineterminator="\n")
        writer.writerow(["file", "text", "speaker", "durations"])
        for row in rows:
            writer.writerow([row["file"], row["text"], row["speaker"], " ".join(map(str, row["durations"]))])
    return rows


def read_source() -> list[dict]:
    """The file as the csv module reads it: what the Engine must read."""
    with open(SPEECH_DIR / "metadata.csv", encoding="utf-8", newline="") as f:
        records = list(csv.DictReader(f, delimiter="|", quotechar='"'))
    return [{"file": r["file"], "text": r["text"].strip(" \t\r\n"), "speaker": r["speaker"].strip(" \t\r\n"),
             "durations": [int(d) for d in r["durations"].split()]} for r in records]


def speech_batches(order: list[int], train: bool, drop_last: bool, ids: list[list[int]], speaker_ids: list[int],
                   fitted: list[list[int]], frames: list[int]) -> list[dict]:
    """RecordingsBatcher::GetNextBatch over `order`: batches of BATCH_SIZE, the
    last one short unless drop-last leaves it out (Train only)."""
    out, at = [], 0
    while at < len(order):
        n = min(BATCH_SIZE, len(order) - at)
        if drop_last and train and n < BATCH_SIZE:
            break
        rows = order[at:at + n]
        at += n
        left = len(order) - at
        width = max(len(ids[r]) for r in rows)
        out.append({
            "rows": rows,
            "last": left == 0 or (drop_last and train and left < BATCH_SIZE),
            "text": [ids[r] + [0] * (width - len(ids[r])) for r in rows],
            "text_lengths": [len(ids[r]) for r in rows],
            "speakers": [speaker_ids[r] for r in rows],
            "durations": [fitted[r] + [0] * (width - len(fitted[r])) for r in rows],
            "audio_lengths": [frames[r] for r in rows],
        })
    return out


def main() -> None:
    import torch
    import torchaudio

    written = write_source()
    rows = read_source()
    assert [r["file"] for r in rows] == [w["file"] for w in written]

    names = sorted({r["speaker"] for r in rows})
    groups = [names.index(r["speaker"]) for r in rows]
    partition = grouped_split(groups, (SPLIT["train"], SPLIT["val"], SPLIT["test"]), SPLIT["shuffle"], SPLIT["seed"])
    parts = {p: [i for i, q in enumerate(partition) if q == k] for k, p in enumerate(("train", "val", "test"))}

    texts = [r["text"].lower() for r in rows]
    for text, row in zip(texts, rows):
        assert len(text) == len(row["text"]), "a lower case that is not one character to one"
    counts = Counter(c for i in parts["train"] for c in texts[i])
    tokens = SPECIALS + [c for c, _ in sorted(counts.items(), key=lambda item: (-item[1], item[0]))]
    id_of = {t: i for i, t in enumerate(tokens)}
    offsets, ids = [0], []
    for text in texts:
        ids.extend(id_of.get(c, 1) for c in text)
        offsets.append(len(ids))
    unknown = {}
    for part, members in parts.items():
        missing = Counter(c for i in members for c in texts[i] if c not in id_of)
        unknown[part] = dict(sorted(missing.items()))

    speakers = sorted({rows[i]["speaker"] for i in parts["train"]})
    speaker_ids = [speakers.index(r["speaker"]) if r["speaker"] in speakers else -1 for r in rows]

    mel = torchaudio.transforms.MelSpectrogram(sample_rate=RATE, n_fft=N_FFT, hop_length=HOP, n_mels=N_MELS,
                                               power=2.0, center=True, pad_mode="reflect", norm=None,
                                               mel_scale="htk")
    to_db = torchaudio.transforms.AmplitudeToDB(stype="power", top_db=TOP_DB)
    frames, values, mels = [], [], []
    for row in written:
        x = torch.from_numpy(row["pcm"].astype(np.float32) / 32768.0)
        m = to_db(mel(x).double())  # [mels, frames]
        frames.append(int(m.shape[1]))
        assert frames[-1] == frames_of(len(row["pcm"])), "a centred STFT's frames"
        mels.append(m.T.numpy())  # [frames, mels], float64
        values.append(m.T.reshape(-1).float().tolist())
    largest = max(abs(v) for row in values for v in row)

    # Durations: as the column holds them, and fitted to each row's frames.
    assert [r["durations"] for r in rows] == [w["durations"] for w in written]
    fitted = [fit_durations(r["durations"], frames[i]) for i, r in enumerate(rows)]
    assert all(f is not None and sum(f) == frames[i] for i, f in enumerate(fitted))

    # Normalize per bin over the Train rows' real frames, in float64.
    train_frames = np.concatenate([mels[i] for i in parts["train"]], axis=0)
    bin_mean = train_frames.mean(axis=0)
    bin_std = np.sqrt(((train_frames - bin_mean) ** 2).mean(axis=0))
    bin_std[bin_std <= 1e-12] = 1.0

    # The batches.
    row_ids = [ids[offsets[i]:offsets[i + 1]] for i in range(len(rows))]
    orders = [shuffle(list(parts["train"]), MT19937(training_epoch_seed(LOADER_SEED, e) & 0xFFFFFFFF))
              for e in range(1, EPOCHS + 1)]
    batching = {"loader_seed": LOADER_SEED, "batch_size": BATCH_SIZE, "epochs": EPOCHS, "cases": {}}
    for case, drop_last in (("plain", False), ("drop_last", True)):
        batching["cases"][case] = {
            "drop_last": drop_last,
            "train": [speech_batches(order, True, drop_last, row_ids, speaker_ids, fitted, frames) for order in orders],
            "val": speech_batches(parts["val"], False, drop_last, row_ids, speaker_ids, fitted, frames),
            "test": speech_batches(parts["test"], False, drop_last, row_ids, speaker_ids, fitted, frames),
        }

    fixture = {
        "summary": f"{len(rows)} WAV of {len(names)} speakers, {RATE} Hz, a pipe file with a header; Mel n_fft {N_FFT} "
                   f"hop {HOP} {N_MELS} mels, dB top {TOP_DB:g}",
        "torch_version": torch.__version__, "torchaudio_version": torchaudio.__version__,
        "numpy_version": np.__version__,
        "csv": "speech/metadata.csv", "delimiter": "|", "group_column": "speaker", "durations_column": "durations",
        "lowercase": True,
        "sample_rate": RATE, "n_fft": N_FFT, "hop": HOP, "n_mels": N_MELS, "top_db": TOP_DB,
        "split": SPLIT,
        "files": [r["file"] for r in rows],
        "texts": [r["text"] for r in rows],
        "speakers": [r["speaker"] for r in rows],
        "partition": partition,
        "tokens": tokens,
        "offsets": offsets,
        "ids": ids,
        "unknown": unknown,
        "speaker_map": speakers,
        "speaker_ids": speaker_ids,
        "frames": frames,
        "mel_tolerance": 1e-4 * largest,
        "mel": {str(i): v for i, v in enumerate(values)},
        "durations": [r["durations"] for r in rows],
        "fitted_durations": fitted,
        "per_bin": {"mean": bin_mean.tolist(), "std": bin_std.tolist(), "frames": int(train_frames.shape[0])},
        "batching": batching,
    }
    print(f"speech: {len(rows)} rows, parts {[partition.count(p) for p in range(3)]}, {len(tokens)} tokens, "
          f"speakers in Train {speakers}, unknown {unknown}, frames {frames}, Train orders {orders}")
    OUTPUT.write_text(json.dumps(fixture, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {OUTPUT}")


if __name__ == "__main__":
    main()
