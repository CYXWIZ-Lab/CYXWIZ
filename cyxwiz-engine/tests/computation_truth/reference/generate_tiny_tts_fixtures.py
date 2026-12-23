#!/usr/bin/env python3
"""The text to speech example trained by PyTorch (TOFIX251 251.20): the
committed graph examples/cyxgraph/speech/tiny_tts.cyxgraph on its committed
corpus, 20 steps, with nothing of the Engine but the graph's PyTorch export.

Input: fixtures/tiny_tts/export.py and modules.json (the export's module of
each node), written by `test_tiny_tts_example --write-export <that folder>`,
the graph itself (its settings) and examples/datasets/tiny_speech.

The data path in Python, from the graph's settings:
  - the rows of utterances.csv (the csv module), split by the Data Split's
    ratios and seed (generate_data_parity_fixtures.assign_split);
  - the character vocabulary and the speaker map of the Train rows;
  - each recording's Mel by torchaudio (MelSpectrogram, AmplitudeToDB with
    top_db 80), Normalize per bin over the Train rows' frames in float64;
  - the Train batches of epochs 1 and 2: the Data Loader's seed, one shuffle an
    epoch (portable_random), each batch padded to its longest row.

The export is held first against a model written here from torch's own modules
(TinyTts: the same starting weights, both outputs and every parameter's
gradient within 1e-5). Then its example training loop runs, uncommented, over
those batches: 18 of epoch 1 and 2 of epoch 2.

The start must be one PyTorch itself holds: a ReLU input next to 0 falls on
either side by rounding alone, and the 20 steps then end apart. So the loop runs
again from the starting weights moved by about one float32 rounding, NUDGES
times, and a seed whose steps leave HELD_SHARE of the tolerance is passed over.

Written: fixtures/tiny_tts/init.pth (the starting weights), step1.pth,
step10.pth and step20.pth (every parameter after those steps), noise.pth (1
where a value's gradient is only rounding, an attention's key bias, 0 elsewhere), and
fixtures/tiny_tts_pytorch.json: the running loss after each step (each loss's
mean over the epoch's real values so far times its weight, summed), the rows of
each batch, the tolerance and what it was made from.

    <torchaudio venv>/Scripts/python generate_tiny_tts_fixtures.py
(the venv: computation_truth/README.md, "Audio DSP against torchaudio")
"""

from __future__ import annotations

import contextlib
import csv
import hashlib
import json
import math
import wave
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torchaudio

from generate_data_parity_fixtures import assign_split, training_epoch_seed
from generate_train_trajectory_fixtures import NOISE_GRADIENT, loop_names, split_export
from portable_random import MT19937, shuffle

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures"
FOLDER = FIXTURES / "tiny_tts"
OUTPUT = FIXTURES / "tiny_tts_pytorch.json"
ROOT = Path(__file__).resolve().parents[4]
GRAPH = ROOT / "examples" / "cyxgraph" / "speech" / "tiny_tts.cyxgraph"

SEED = 25120
STEPS = 20
HELD = (1, 10, 20)
TOLERANCE = {"atol": 1e-4, "rtol": 1e-4}
REFERENCE_TOLERANCE = 1e-5
NUDGES, NUDGE, HELD_SHARE = 12, 6e-8, 0.75
SPECIALS = ["[PAD]", "[UNK]", "[BOS]", "[EOS]"]


def text_of(path: Path) -> str:
    return path.read_text(encoding="utf-8").replace("\r\n", "\n")


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def pad(rows: list[torch.Tensor]) -> torch.Tensor:
    return torch.nn.utils.rnn.pad_sequence(rows, batch_first=True)


class TinyTts(torch.nn.Module):
    """The example's model from torch's own modules."""

    def __init__(self, tokens: int, speakers: int, width: int, heads: int, feedforward: int, bins: int):
        super().__init__()

        def encoder():
            return torch.nn.TransformerEncoderLayer(width, heads, feedforward, dropout=0.0, batch_first=True)

        self.text = torch.nn.Embedding(tokens, width)
        self.text_encoders = torch.nn.ModuleList([encoder(), encoder()])
        self.speaker = torch.nn.Embedding(speakers, width)
        self.durations = torch.nn.Linear(width, 1)
        self.frame_encoders = torch.nn.ModuleList([encoder(), encoder()])
        self.mel = torch.nn.Linear(width, bins)

    def forward(self, text, speaker, durations):
        width = self.text.weight.shape[1]
        rate = torch.exp(torch.arange(0, width, 2) * (-math.log(10000.0) / width))
        turns = torch.arange(text.shape[1])[:, None] * rate[None, :]
        x = self.text(text) + torch.stack((turns.sin(), turns.cos()), dim=2).reshape(text.shape[1], width)
        for encoder in self.text_encoders:
            x = encoder(x, src_key_padding_mask=text == 0)
        x = x + self.speaker(speaker)[:, None, :]
        frames = pad([torch.repeat_interleave(row, n, dim=0) for row, n in zip(x, durations)])
        past = torch.arange(frames.shape[1])[None, :] >= durations.sum(1)[:, None]
        for encoder in self.frame_encoders:
            frames = encoder(frames, src_key_padding_mask=past)
        return self.mel(frames), self.durations(x)


MODULES = {"Text embedding": "text", "Text encoder 1": "text_encoders.0", "Text encoder 2": "text_encoders.1",
           "Speaker embedding": "speaker", "Duration head": "durations", "Frame encoder 1": "frame_encoders.0",
           "Frame encoder 2": "frame_encoders.1", "Mel head": "mel"}


def check_against_torch(model: torch.nn.Module, module_of: dict[str, str], sizes: dict[str, int],
                        batch: dict[str, torch.Tensor], arguments: list[str]) -> dict[str, float]:
    """The export against TinyTts on one batch; raises past the tolerance."""
    def renamed(name: str) -> str:
        module, rest = name.split(".", 1)
        return MODULES[module_of[module]] + "." + rest

    reference = TinyTts(**sizes)
    reference.load_state_dict({renamed(n): v for n, v in model.state_dict().items() if "encoding" not in n})
    outputs = model(*(batch[a] for a in arguments))
    expected = reference(batch["text"], batch["speaker"], batch["durations"])
    generator = torch.Generator().manual_seed(SEED)
    upstream = [torch.randn(e.shape, generator=generator) for e in expected]
    model.zero_grad()
    torch.autograd.backward(outputs, upstream)
    torch.autograd.backward(expected, upstream)
    theirs = dict(reference.named_parameters())
    off = {"outputs": max(float((o - e).detach().abs().max()) for o, e in zip(outputs, expected)),
           "gradients": max(float((p.grad - theirs[renamed(n)].grad).abs().max()) /
                            max(1.0, float(theirs[renamed(n)].grad.abs().max())) for n, p in model.named_parameters())}
    model.zero_grad()
    if max(off.values()) > REFERENCE_TOLERANCE:
        raise ValueError(f"the export differs from torch's own model: {off}")
    return off


class Data:
    """The corpus as the graph's Data Input, Split, Loader, Mel and Normalize
    give it."""

    def __init__(self, graph: dict[str, Any]):
        settings = {n["name"]: n["parameters"] for n in graph["nodes"]}
        source, split, self.loader = settings["Tiny speech"], settings["Data Split"], settings["Data Loader"]
        self.table = ROOT / source["file_path"]
        with open(self.table, encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        shares = tuple(float(split[k]) for k in ("train_ratio", "val_ratio", "test_ratio"))
        parts = assign_split([0] * len(rows), shares, split["shuffle"] == "true", int(split["seed"]))
        self.train = [i for i, p in enumerate(parts) if p == 0]
        counts = Counter(c for i in self.train for c in rows[i]["text"])
        tokens = SPECIALS + [c for c, _ in sorted(counts.items(), key=lambda item: (-item[1], item[0]))]
        speakers = sorted({rows[i]["speaker"] for i in self.train})
        self.text = [torch.tensor([tokens.index(c) if c in tokens else 1 for c in r["text"]]) for r in rows]
        self.speaker = [speakers.index(r["speaker"]) for r in rows]
        self.durations = [torch.tensor([int(d) for d in r["durations"].split()]) for r in rows]

        mel_node = settings["Mel Spectrogram"]
        mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=int(source["sample_rate"]), n_fft=int(mel_node["n_fft"]),
            hop_length=int(mel_node["hop_length"]), n_mels=int(mel_node["n_mels"]))
        to_db = torchaudio.transforms.AmplitudeToDB(stype="power", top_db=80.0)
        mels = []
        for row, durations in zip(rows, self.durations):
            with wave.open(str(self.table.parent / row["file"])) as sound:
                pcm = np.frombuffer(sound.readframes(sound.getnframes()), "<i2")
            mels.append(to_db(mel(torch.from_numpy(pcm.astype(np.float32) / 32768.0)).double()).T)
            assert mels[-1].shape[0] == int(durations.sum()), "exact durations"
        frames = torch.cat([mels[i] for i in self.train])
        mean, std = frames.mean(0), frames.std(0, unbiased=False)
        self.audio = [((m - mean) / std).float() for m in mels]

    def batches(self, epoch: int) -> list[list[int]]:
        size, seed = int(self.loader["batch_size"]), int(self.loader["seed"])
        order = shuffle(list(self.train), MT19937(training_epoch_seed(seed, epoch) & 0xFFFFFFFF))
        return [order[i:i + size] for i in range(0, len(order), size)]

    def batch(self, rows: list[int]) -> dict[str, torch.Tensor]:
        """By the names the export's loop unpacks."""
        return {"text": pad([self.text[r] for r in rows]), "speaker": torch.tensor([self.speaker[r] for r in rows]),
                "audio": pad([self.audio[r] for r in rows]),
                "audio_lengths": torch.tensor([len(self.audio[r]) for r in rows]),
                "durations": pad([self.durations[r] for r in rows]),
                "durations_lengths": torch.tensor([len(self.text[r]) for r in rows])}


class RecordingLoader:
    """The loop's train_loader: one epoch's batches each time it is read, STEPS
    in all. It records the step just done before each next batch."""

    def __init__(self, data: Data, names: list[str], model: torch.nn.Module, weights: list[float],
                 calls: list[tuple[float, float]]):
        self.data, self.names, self.model, self.weights, self.calls = data, names, model, weights, calls
        self.epoch = 0
        self.running: list[float] = []
        self.rows: list[list[int]] = []
        self.held: dict[int, dict[str, torch.Tensor]] = {}
        self.largest: dict[str, torch.Tensor] = {}

    def __iter__(self):
        self.epoch += 1
        sums = [[0.0, 0.0] for _ in self.weights]
        for rows in self.data.batches(self.epoch):
            if len(self.running) == STEPS:
                return
            batch = self.data.batch(rows)
            yield tuple(batch[n] for n in self.names)
            self.rows.append(rows)
            assert len(self.calls) == len(self.weights), "one masked loss for each of the graph's losses"
            for total, (value, count) in zip(sums, self.calls):
                total[0] += value * count
                total[1] += count
            self.calls.clear()
            self.running.append(sum(w * s / n for w, (s, n) in zip(self.weights, sums)))
            for name, p in self.model.named_parameters():
                g = p.grad.detach().abs()
                self.largest[name] = torch.maximum(self.largest.get(name, g), g)
            if len(self.running) in HELD:
                self.held[len(self.running)] = parameters_of(self.model)


def parameters_of(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {n: p.detach().clone() for n, p in model.named_parameters()}


def train(code: str, data: Data, weights: list[float], start: dict[str, torch.Tensor]) -> tuple[RecordingLoader, dict]:
    """The export's own loop from these starting weights."""
    setup, loop = split_export(code)
    namespace = model_of(setup)
    model = namespace["model"]
    names, _, _ = loop_names(loop)
    first = data.batch(data.batches(1)[0])
    with torch.no_grad():
        model(*(first[a] for a in arguments_of(loop)))  # materialises the lazy layers
        for name, p in model.named_parameters():
            p.copy_(start[name])
    calls: list[tuple[float, float]] = []
    masked_loss = namespace["masked_loss"]

    def recording_masked_loss(criterion, output, target, lengths, reduction="mean"):
        value = masked_loss(criterion, output, target, lengths, reduction)
        calls.append((float(value.detach()), float(lengths.sum())))
        return value

    namespace["masked_loss"] = recording_masked_loss
    loader = RecordingLoader(data, names, model, weights, calls)
    namespace.update({"train_loader": loader, "num_epochs": 2})
    with contextlib.redirect_stdout(None):
        exec(compile(loop, "export.py (example loop)", "exec"), namespace)
    assert len(loader.running) == STEPS and sorted(loader.held) == list(HELD)
    # A gradient of exactly 0 (a character no text holds) moves nothing on either side.
    noise = {n: ((g > 0) & (g < NOISE_GRADIENT)).float() for n, g in loader.largest.items()}
    return loader, noise


def model_of(setup: str) -> dict[str, Any]:
    namespace: dict[str, Any] = {"__name__": "__main__"}
    with contextlib.redirect_stdout(None):  # it prints the model
        exec(compile(setup, "export.py (setup)", "exec"), namespace)
    return namespace


def arguments_of(loop: str) -> list[str]:
    return loop.split("= model(", 1)[1].split(")", 1)[0].split(", ")


def nudged_apart(code: str, data: Data, weights: list[float], start: dict[str, torch.Tensor], loader: RecordingLoader,
                 noise: dict[str, torch.Tensor]) -> float:
    """The most tolerances a rounding-sized nudge of the start moves a parameter."""
    worst = 0.0
    for seed in range(NUDGES):
        generator = torch.Generator().manual_seed(seed)
        moved = {n: p * (1 + NUDGE * torch.randn(p.shape, generator=generator)) for n, p in start.items()}
        held = train(code, data, weights, moved)[0].held
        for step in HELD:
            for name, p in loader.held[step].items():
                off = (held[step][name] - p).abs() / (TOLERANCE["atol"] + TOLERANCE["rtol"] * p.abs())
                worst = max(worst, float((off * (1 - noise[name])).max()))
        if worst > HELD_SHARE:
            break
    return worst


def main() -> None:
    graph = json.loads(text_of(GRAPH))
    settings = {n["name"]: n["parameters"] for n in graph["nodes"]}
    code = text_of(FOLDER / "export.py")
    setup, loop = split_export(code)
    data = Data(graph)
    arguments = arguments_of(loop)
    first = data.batch(data.batches(1)[0])
    # In the order the loop computes them: by the losses' nodes.
    weights = [float(n["parameters"].get("loss_weight", "1")) for n in graph["nodes"] if n["name"].endswith(" loss")]
    for seed in range(SEED, SEED + 20):
        torch.manual_seed(seed)
        model = model_of(setup)["model"]
        with torch.no_grad():
            model(*(first[a] for a in arguments))
        start = parameters_of(model)
        loader, noise = train(code, data, weights, start)
        apart = nudged_apart(code, data, weights, start, loader, noise)
        print(f"seed {seed}: a nudge moves it {apart:.3f} tolerances", flush=True)
        if apart <= HELD_SHARE:
            break
    else:
        raise ValueError("no seed whose steps hold under a nudge")

    modules = json.loads(text_of(FOLDER / "modules.json"))
    encoder = settings["Text encoder 1"]
    sizes = {"tokens": int(settings["Text embedding"]["num_embeddings"]),
             "speakers": int(settings["Speaker embedding"]["num_embeddings"]), "width": int(encoder["d_model"]),
             "heads": int(encoder["num_heads"]), "feedforward": int(encoder["dim_feedforward"]),
             "bins": int(settings["Mel head"]["units"])}
    off = check_against_torch(model, modules, sizes, first, arguments)
    torch.save(start, FOLDER / "init.pth")
    for step, parameters in loader.held.items():
        torch.save(parameters, FOLDER / f"step{step}.pth")
    torch.save(noise, FOLDER / "noise.pth")
    fixture = {
        "summary": "examples/cyxgraph/speech/tiny_tts.cyxgraph, 20 steps by its PyTorch export on its corpus",
        "torch_version": torch.__version__, "torchaudio_version": torchaudio.__version__,
        "numpy_version": np.__version__, "seed": seed,
        "export_sha256": sha256(code), "corpus_sha256": sha256(text_of(data.table)),
        "export_against_torch": off,
        "tolerance": TOLERANCE,
        "nudged": {"runs": NUDGES, "relative": NUDGE, "tolerances_apart": apart},
        "rows": loader.rows,
        "running_losses": loader.running,
    }
    OUTPUT.write_text(json.dumps(fixture, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"{sum(p.numel() for p in model.parameters())} parameters, Train {len(data.train)}, loss "
          f"{loader.running[0]:.6f} -> {loader.running[-1]:.6f}, the export against torch's own model {off}, "
          f"moved by rounding only {[n for n, m in noise.items() if m.any()]}")


if __name__ == "__main__":
    main()
