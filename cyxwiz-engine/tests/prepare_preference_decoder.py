"""Prepare an opt-in real decoder test. All files must already be local.

Usage: python prepare_preference_decoder.py SOURCE OUTPUT [--graph]
With --graph, build and run test_preference_graph OUTPUT NEW_RUN_DIRECTORY. The default produces the small step test.
Requires NumPy and sentencepiece (validated with 0.2.1).
Use the listed SHA-256 hashes and revisions. Do not commit the downloads or outputs.
From https://huggingface.co/karpathy/tinyllamas at 0bd21da7698eaf29a0d7de3992de8a46ef624add
copy stories260K/{stories260K.bin,tok512.model} into SOURCE.
From https://huggingface.co/datasets/Anthropic/hh-rlhf at 09be8c5bbc57cb3887f3a9732ad6aa7ec602a1fa
copy helpful-base/{train.jsonl.gz,test.jsonl.gz} into SOURCE.
Build test_preference_decoder then run test_preference_decoder OUTPUT NEW_RUN_DIRECTORY.
Use this small sample only to qualify training mechanics, not model quality.
"""

import gzip
import hashlib
import json
import struct
import sys
from pathlib import Path

import numpy as np
import sentencepiece as sp

graph = sys.argv[3:] == ["--graph"]
if len(sys.argv) != 3 and not graph:
    raise SystemExit(__doc__)
p = Path(sys.argv[1])
destination = Path(sys.argv[2])
for name, digest in {
    "stories260K.bin": "b0a507e7ad0f626624f17112325e66691f9076d622e1d3274d103d00299f2696",
    "tok512.model": "dfff07d929db979913f166ec94a6f5ecad4c70cfed8eb5c9cbe7e464455e46f5",
    "train.jsonl.gz": "518a5bf288456fc9f3b7c980c54116fba0c52f274d3f4d344675d83e4058f6f4",
    "test.jsonl.gz": "8be3fc1a13b27901631696f2be6f184c799f1baeaf145f53ac5db24960adc37b",
}.items():
    if hashlib.sha256((p / name).read_bytes()).hexdigest() != digest:
        raise ValueError("Wrong file revision: " + name)

tok = sp.SentencePieceProcessor(model_file=str(p / "tok512.model"))
seen = set()


def examples(split, num):
    samples = []
    with gzip.open(p / (split + ".jsonl.gz"), "rt", encoding="utf8") as src:
        for i, line in enumerate(src):
            item = json.loads(line)
            x, y = [
                item[key].rsplit("\n\nAssistant:", 1) for key in ("chosen", "rejected")
            ]
            if len(x) != 2 or len(y) != 2 or x[0] != y[0] or x[0].count("Human:") != 1:
                continue
            q = x[0].split("Human:", 1)[1].strip()
            a, b = x[1].strip(), y[1].strip()
            if not q or not a or not b or a == b or max(len(a), len(b)) + len(q) > 195:
                continue
            # Tokenize prompt and each response independently at the turn boundary.
            prompt = [tok.bos_id()] + tok.encode(q + "\nAnswer:")
            chosen = tok.encode(a) + [tok.eos_id()]
            rejected = tok.encode(b) + [tok.eos_id()]
            if chosen == rejected or max(len(chosen), len(rejected)) + len(prompt) > 96:
                continue
            key = tuple(prompt)
            if key in seen:
                continue
            seen.add(key)
            row = [prompt, chosen, rejected]
            samples.append((i, row))
            if len(samples) == num:
                return samples
    raise ValueError(len(samples))


train = examples("train", 6)
test = examples("test", 4)
if graph:
    # Both small-test splits are already in seen. Reserve test prompts before
    # sampling train and validation so exact duplicates cannot cross splits.
    test = examples("test", 48)
    pool = examples("train", 160)
    train, validation = pool[:128], pool[128:]
    test = validation + test
print(
    "Rows and token counts",
    [(i, list(map(len, row))) for i, row in train + test],
    flush=True,
)
raw = (p / "stories260K.bin").read_bytes()
d, h, L, n, g, V, C = struct.unpack("<7i", raw[:28])
assert n % g == 0 and d % n == 0 and V == tok.vocab_size()
x = np.frombuffer(raw[28:], dtype="<f4")


def take(*shape):
    global x
    a = int(np.prod(shape))
    w, x = x[:a], x[a:]
    return w.reshape(shape)


E = take(V, d)
A = take(L, d)
K = d * g // n
Wq, Wk, Wv, Wo = [take(L, w, d) for w in (d, K, K, d)]
B = take(L, d)
W1 = take(L, h, d)
W2 = take(L, d, h)
W3 = take(L, h, d)
F = take(d)
assert len(x) == C * d // n


def rms(x, w):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + 1e-5) * w


def logits(ids):
    x = E[ids].astype("float64")
    t = len(x)
    r = d // n
    f = np.outer(np.arange(t), 10000.0 ** (-np.arange(0, r, 2) / r))[:, None, :]

    def rot(y):
        a, b = y[..., ::2], y[..., 1::2]
        return np.stack(
            [a * np.cos(f) - b * np.sin(f), a * np.sin(f) + b * np.cos(f)], axis=-1
        ).reshape(y.shape)

    for i in range(L):
        z = rms(x, A[i])
        q, k, v = [(z @ w[i].T).reshape(t, -1, r) for w in (Wq, Wk, Wv)]
        q = rot(q)
        k = rot(k)
        k, v = [np.repeat(u, n // g, axis=1) for u in (k, v)]
        s = np.einsum("thd,shd->hts", q, k) / np.sqrt(r)
        s[:, np.triu_indices(t, 1)[0], np.triu_indices(t, 1)[1]] = -np.inf
        s = np.exp(s - s.max(-1, keepdims=True))
        s /= s.sum(-1, keepdims=True)
        x = x + np.einsum("hts,shd->thd", s, v).reshape(t, d) @ Wo[i].T
        z = rms(x, B[i])
        a = z @ W1[i].T
        x = x + (a / (1 + np.exp(-a)) * (z @ W3[i].T)) @ W2[i].T
    return rms(x, F) @ E.T


ids = test[0][1][0]
out = logits(ids)
print("oracle", len(ids), out.min(), out.max(), out[-1].argmax(), flush=True)


# Convert adjacent complex pairs to the backend's half-split rotation.
def split_rope(w):
    return w.reshape(-1, d // n // 2, 2, d).transpose(0, 2, 1, 3).reshape(w.shape)


params = {"layer0.weight": E, f"layer{L + 1}.gamma": F}
for i in range(L):
    for key, value in {
        "self_attn.W_q": split_rope(Wq[i]),
        "self_attn.W_k": split_rope(Wk[i]),
        "self_attn.W_v": Wv[i],
        "self_attn.W_o": Wo[i],
        "norm1.gamma": A[i],
        "norm2.gamma": B[i],
        "ffn_gate.weights": W1[i],
        "linear2.weights": W2[i],
        "linear1.weights": W3[i],
    }.items():
        params[f"layer{i + 1}." + key] = value
destination.mkdir(parents=True, exist_ok=False)
if graph:
    vocabulary = [tok.id_to_piece(i) for i in range(V)]
    (destination / "vocabulary.json").write_text(json.dumps(vocabulary), encoding="utf-8")
with (
    (destination / "config.txt").open("w") as meta,
    (destination / "weights.bin").open("wb") as weights,
):
    print(d, h, L, n, g, V, C, tok.eos_id(), len(train), len(test), file=meta)
    if graph:
        print(len(validation), 96, file=meta)
    for k, a in sorted(params.items()):
        print(k, a.size, file=meta)
        weights.write(a.astype("<f4").tobytes())
    for i, row in train + test:
        for arr in row:
            print(len(arr), *arr, file=meta)
    weights.write(out.astype("<f4").tobytes())
print("parameters", sum(a.size for a in params.values()))
