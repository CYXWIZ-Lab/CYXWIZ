"""PyTorch fixture for a speech model that speaks (SpeakModel, speak_model.h).

The model, from torch's own modules, in float64 and evaluation mode: the
characters' Embedding, plus a learned position table's first rows, plus the
speaker's Embedding; a TransformerEncoderLayer; a Linear duration head; each
character's encoding repeated by round(scale x (e^p - 1) / speed) frames, at
least one (torch.repeat_interleave); a TransformerEncoderLayer over the frames;
a Linear to the Mel bands; then Normalize undone, mel x std + mean per band.

Written for each case: the text, the speaker, the speed, the frames of every
character and the Mel. The weights are written under the Engine's names, by the
node of the graph test_speak_model builds; float32 holds each exactly.

A duration within MARGIN of a half would round apart in float32: refused here,
so the seed must be changed.

    python generate_speak_mel_fixtures.py      (in an environment with torch)
"""

import json
from pathlib import Path

import torch

OUT = Path(__file__).resolve().parent.parent / "fixtures" / "speak_mel_pytorch.json"

SEED = 25118
WIDTH, HEADS, FEEDFORWARD, BINS, POSITIONS = 8, 2, 16, 12, 40
DURATION_SCALE = 1.25
CHARACTERS = list(" abcdehilorstwy")
SPECIALS = ["[PAD]", "[UNK]", "[BOS]", "[EOS]"]
SPEAKERS = ["ann", "bob", "cid"]
MARGIN = 0.01
# text, speaker, speed; "q" and "z" are not in the vocabulary.
CASES = [
    ("one_speed", "the cat sat", "bob", 1.0),
    ("fast", "a hot day so i sail west", "ann", 2.0),
    ("slow", "hello world", "cid", 0.5),
    ("unknown_characters", "a quiz", "ann", 1.0),
]


def rounded(values):
    return [float(v) for v in values.detach().reshape(-1).tolist()]


def weight(t):
    return {"shape": list(t.shape), "values": rounded(t)}


class SpeechReference(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.text = torch.nn.Embedding(len(SPECIALS) + len(CHARACTERS), WIDTH)
        self.positions = torch.nn.Embedding(POSITIONS, WIDTH)
        self.speaker = torch.nn.Embedding(len(SPEAKERS), WIDTH)
        self.encoder = torch.nn.TransformerEncoderLayer(WIDTH, HEADS, FEEDFORWARD, dropout=0.0, batch_first=True)
        self.duration = torch.nn.Linear(WIDTH, 1)
        self.decoder = torch.nn.TransformerEncoderLayer(WIDTH, HEADS, FEEDFORWARD, dropout=0.0, batch_first=True)
        self.mel = torch.nn.Linear(WIDTH, BINS)

    def forward(self, ids, speaker, speed):
        x = self.text(ids) + self.positions(torch.arange(ids.shape[1]))[None] + self.speaker(speaker)[:, None]
        encoded = self.encoder(x)
        predicted = torch.expm1(self.duration(encoded)[0, :, 0]) * DURATION_SCALE / speed
        distance = (predicted - torch.floor(predicted) - 0.5).abs()
        assert float(distance.min()) > MARGIN, "a duration lies within the margin of a half: change the seed"
        frames = torch.clamp(torch.floor(predicted + 0.5), min=1).to(torch.long)
        return self.mel(self.decoder(torch.repeat_interleave(encoded[0], frames, dim=0)[None]))[0], frames


def encoder_weights(layer):
    q, k, v = layer.self_attn.in_proj_weight.chunk(3)
    b_q, b_k, b_v = layer.self_attn.in_proj_bias.chunk(3)
    return {
        "self_attn.W_q": weight(q), "self_attn.W_k": weight(k), "self_attn.W_v": weight(v),
        "self_attn.b_q": weight(b_q), "self_attn.b_k": weight(b_k), "self_attn.b_v": weight(b_v),
        "self_attn.W_o": weight(layer.self_attn.out_proj.weight), "self_attn.b_o": weight(layer.self_attn.out_proj.bias),
        "linear1.weights": weight(layer.linear1.weight), "linear1.bias": weight(layer.linear1.bias),
        "linear2.weights": weight(layer.linear2.weight), "linear2.bias": weight(layer.linear2.bias),
        "norm1.gamma": weight(layer.norm1.weight), "norm1.beta": weight(layer.norm1.bias),
        "norm2.gamma": weight(layer.norm2.weight), "norm2.beta": weight(layer.norm2.bias),
    }


def linear_weights(layer):
    return {"weight": weight(layer.weight), "bias": weight(layer.bias)}


def main():
    torch.manual_seed(SEED)
    model = SpeechReference()
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.05 * torch.randn_like(p))  # no zero bias left
        model.duration.bias.fill_(1.1)  # about two frames a character
    model = model.to(torch.float64).eval()
    mean = (torch.randn(BINS) - 4.0).to(torch.float64)
    std = (torch.rand(BINS) + 0.8).to(torch.float64)

    tokens = SPECIALS + CHARACTERS
    cases = []
    with torch.no_grad():
        for name, text, speaker, speed in CASES:
            ids = torch.tensor([[tokens.index(c) if c in tokens else 1 for c in text]])
            mel, frames = model(ids, torch.tensor([SPEAKERS.index(speaker)]), speed)
            mel = mel * std + mean
            cases.append({"name": name, "text": text, "speaker": speaker, "speed": speed, "frames": frames.tolist(),
                          "mel": weight(mel)})

    fixture = {
        "schema_version": 1, "torch_version": torch.__version__, "seed": SEED, "tokens": tokens, "speakers": SPEAKERS, "width": WIDTH,
        "heads": HEADS, "feedforward": FEEDFORWARD, "bins": BINS, "positions": POSITIONS,
        "duration_scale": DURATION_SCALE, "mean": rounded(mean), "std": rounded(std),
        "weights": {
            "Text embedding": {"weight": weight(model.text.weight)},
            "Positions": {"weight": weight(model.positions.weight)},
            "Speaker embedding": {"weight": weight(model.speaker.weight)},
            "Text encoder": encoder_weights(model.encoder),
            "Duration head": linear_weights(model.duration),
            "Frame encoder": encoder_weights(model.decoder),
            "Frames head": linear_weights(model.mel),
        },
        "cases": cases,
    }
    OUT.write_text(json.dumps(fixture) + "\n", encoding="utf-8", newline="\n")
    for case in cases:
        print(case["name"], "frames", sum(case["frames"]), case["frames"])


if __name__ == "__main__":
    main()
