#!/usr/bin/env python3
"""Generates docs/reference/compute-paths-by-device.md ("What runs on my hardware").

    python scripts/docs/generate_compute_paths.py [--check]

The page is written from the registry of record of the compute path standard:
the table kDeclaredComputePaths in
cyxwiz-backend/include/cyxwiz/gpu_execution_modes.h, read as text (no build is
needed). Each row says, for one operation family on one device family, the
path the Engine promises (a provider or ArrayFire), the request it is promised
for, its status and its evidence.

With --check nothing is written: the script exits 1 when the committed page
differs from what the table gives, so the table cannot change without its
page. scripts/docs/check_docs.py and ctest compute_paths_docs run that check.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
HEADER = REPO / "cyxwiz-backend" / "include" / "cyxwiz" / "gpu_execution_modes.h"
PAGE = REPO / "docs" / "reference" / "compute-paths-by-device.md"
GENERATOR = "scripts/docs/generate_compute_paths.py"

# The day the page's wording (this file) was last checked against the Engine.
LAST_REVIEWED = "2026-12-10"
SINCE = "1.0.8"

STRING = r'"((?:[^"\\]|\\.)*)"'
ROW = re.compile(
    r"^\s*CYXWIZ_COMPUTE_PATH\((\w+), (\w+), (\w+), (\w+), (\w+), (\w+), "
    + STRING + ", " + STRING + ", " + STRING + r"\),\s*$",
    re.M,
)
REFERENCE_FIELDS = ["batch", "seq", "input", "hidden", "output", "layers", "heads", "head_dim",
                    "height", "width", "kernel", "tensors", "steps", "elements"]

# Device families in the page's order: the enum's name, the column title, the section title.
DEVICES = [
    ("CPU", "CPU", "CPU"),
    ("CUDA", "NVIDIA GPU (CUDA)", "NVIDIA GPU (CUDA)"),
    ("OPENCL", "OpenCL GPU", "OpenCL GPU"),
    ("ONEAPI", "Intel GPU (oneAPI)", "Intel GPU (oneAPI)"),
]

# Operation families in the page's order, in the user's words: as a row's
# title, and inside a sentence. A family that is not listed is not a user's
# operation (the provider interface's own check).
FAMILIES = [
    ("Recurrent", "RNN, LSTM and GRU layers", "RNN, LSTM and GRU layers"),
    ("FusedAttention", "Attention with a declared mask (MultiHeadAttention with a causal or no mask, a decoder block's self-attention)", "attention with a declared mask"),
    ("Convolution2d", "Conv2D", "Conv2D"),
    ("FusedMlp", "Reinforcement learning networks (Dense layers and activations)", "reinforcement learning networks"),
    ("JointAdam", "Adam step (plain Adam, in a model graph or a reinforcement learning run)", "the Adam step"),
    ("PpoSample", "PPO sampling", "PPO sampling"),
    ("PpoLoss", "PPO loss", "the PPO loss"),
    ("PpoGae", "PPO advantages (GAE)", "PPO advantages (GAE)"),
    ("DenseMatmul", "Dense layers of a model (chains of them with their activations, in training)", "the Dense layers of a model"),
    ("EmbeddingIndexing", "Embedding", "embeddings"),
    ("AttentionNormalization", "Normalisation and the other attention forms", "normalisation and the other attention forms"),
    ("ConvolutionPooling", "Conv1D, Conv3D and pooling", "Conv1D, Conv3D and pooling"),
    ("Activation", "Activations", "activations"),
    ("Loss", "Losses", "losses"),
    ("Optimizer", "Other optimizers of a model graph (SGD, AdamW, RMSprop, Adagrad, NAdam)", "the other optimizers of a model graph"),
    ("Reduction", "Reductions", "reductions"),
    ("Transform", "Transforms", "transforms"),
    ("GraphTensorOp", "Graph tensor operations (Add, Concatenate, Split)", "graph tensor operations (Add, Concatenate, Split)"),
    ("Evaluation", "Evaluation metrics", "evaluation metrics"),
]
NOT_ON_THE_PAGE = {"DeviceProbe"}


class TableError(Exception):
    pass


def unescape(text: str) -> str:
    return text.replace('\\"', '"').replace("\\\\", "\\")


def read_table(header: Path = HEADER) -> list[dict]:
    """The rows of kDeclaredComputePaths, in the header's order."""
    text = header.read_text(encoding="utf-8")
    providers = dict(re.findall(r'inline constexpr const char\* (\w+) = "([^"]*)";', text))
    references: dict[str, dict[str, int]] = {}
    for name, values in re.findall(r"inline constexpr GpuReferenceRequest (\w+) = \{([^}]*)\};", text):
        numbers = [int(v) for v in values.replace(" ", "").split(",") if v]
        if numbers and len(numbers) != len(REFERENCE_FIELDS):
            raise TableError(f"reference request {name} has {len(numbers)} values, {len(REFERENCE_FIELDS)} expected")
        references[name] = dict(zip(REFERENCE_FIELDS, numbers or [0] * len(REFERENCE_FIELDS)))
    table = text.split("inline constexpr DeclaredComputePath kDeclaredComputePaths[] = {", 1)
    if len(table) != 2:
        raise TableError("kDeclaredComputePaths was not found in " + str(header))
    body = table[1].split("\n};", 1)[0]
    rows = []
    for m in ROW.finditer(body):
        family, device, mode, provider, status, reference, parity, benchmark, note = m.groups()
        if provider not in providers:
            raise TableError(f"unknown provider constant {provider}")
        if reference not in references:
            raise TableError(f"unknown reference request {reference}")
        rows.append({
            "family": family, "device": device, "mode": mode, "provider": providers[provider],
            "status": status, "reference": references[reference], "parity": unescape(parity),
            "benchmark": unescape(benchmark), "note": unescape(note),
        })
    written = len(re.findall(r"^\s*CYXWIZ_COMPUTE_PATH\(", body, re.M))
    if written != len(rows) or not rows:
        raise TableError(f"{written} rows are written in the table and {len(rows)} were read: keep each row on one "
                         "line with plain string literals")
    known = {name for name, _, _ in FAMILIES} | NOT_ON_THE_PAGE
    for row in rows:
        if row["family"] not in known:
            raise TableError(f"family {row['family']} has no words in {GENERATOR}: add it to FAMILIES")
        if row["device"] not in {d for d, _, _ in DEVICES}:
            raise TableError(f"device family {row['device']} has no column in {GENERATOR}: add it to DEVICES")
    return rows


def runs_on_provider(row: dict) -> bool:
    """A provider that exists today: a shipped or experimental provider entry."""
    return row["mode"] == "NativeProvider" and row["status"] != "Planned"


def path_cell(row: dict) -> str:
    if runs_on_provider(row):
        return f"`{row['provider']}`" + (" (experimental)" if row["status"] == "Experimental" else "")
    if row["mode"] == "Cpu":
        return "The host"
    return "ArrayFire"


def reference_words(row: dict) -> str:
    r = row["reference"]
    family = row["family"]
    if family == "Recurrent":
        layers = "1 layer" if r["layers"] == 1 else f"{r['layers']} stacked layers"
        return f"batch {r['batch']}, {r['seq']} steps, {r['input']} inputs, hidden size {r['hidden']}, {layers}"
    if family == "FusedAttention":
        return f"batch {r['batch']}, {r['seq']} tokens, {r['heads']} heads of {r['head_dim']}"
    if family == "Convolution2d":
        return (f"batch {r['batch']}, {r['height']} x {r['width']} images, {r['input']} to {r['hidden']} channels, "
                f"kernel {r['kernel']}")
    if family == "FusedMlp":
        return (f"{r['input']} inputs, {r['layers']} hidden layers of {r['hidden']} (tanh), {r['output']} outputs, "
                f"minibatch {r['batch']}")
    if family == "DenseMatmul" and r["hidden"]:
        hidden = "1 hidden layer" if r["layers"] == 1 else f"{r['layers']} hidden layers"
        return (f"{r['input']} inputs, {hidden} of {r['hidden']} (ReLU), {r['output']} outputs, "
                f"batch {r['batch']}, forward and backward")
    if family == "JointAdam":
        return f"{r['tensors']} tensors in one step"
    if family in ("PpoSample", "PpoLoss"):
        return f"{r['batch']} rows, {r['output']} actions"
    if family == "PpoGae":
        return f"{r['steps']} steps of {r['batch']} copies"
    return ""


def evidence(text: str) -> str:
    """A test or benchmark source file as code; a measured figure as written."""
    if not text:
        return ""
    return f"`{text}`" if re.fullmatch(r"[\w./-]+\.(cpp|h|py)", text) else text


def render(rows: list[dict]) -> str:
    by_key = {(row["family"], row["device"]): row for row in rows}
    out: list[str] = []
    add = out.append
    add("---")
    add("title: What runs on my hardware")
    add('description: "For each kind of operation and each device family, what computes it: ArrayFire or a CyxWiz provider."')
    add("type: reference")
    add("area: training")
    add("audience: user")
    add("status: experimental")
    add(f"since: {SINCE}")
    add("owner: training")
    add(f"last_reviewed: {LAST_REVIEWED}")
    add("generated: true")
    add("related:")
    add("  - ../concepts/gpu-providers.md")
    add("  - ../concepts/expected-compute-path.md")
    add("  - ../main-window/devices.md")
    add("---")
    add("")
    add(f"<!-- Generated by {GENERATOR} from cyxwiz-backend/include/cyxwiz/gpu_execution_modes.h; do not edit. "
        "Change the table and run the script (python scripts/docs/check_docs.py fails until you do). -->")
    add("")
    add("CyxWiz computes with **ArrayFire** on the device you choose in **Preferences > Devices**. On some")
    add("devices a CyxWiz **provider** computes some operations instead, on the same device, because it is")
    add("much faster there or because ArrayFire cannot run them. This page lists, for each kind of operation")
    add("and each device family, the path the Engine expects a run to take. The Engine keeps the same table")
    add("and checks every run against it: see [The expected compute path](../concepts/expected-compute-path.md).")
    add("")
    add("## At a glance")
    add("")
    add("| Operation | " + " | ".join(title for _, title, _ in DEVICES) + " |")
    add("|---" * (len(DEVICES) + 1) + "|")
    listed = [family for family, _, _ in FAMILIES
              if any(runs_on_provider(by_key[(family, device)]) for device, _, _ in DEVICES)]
    for family, words, _ in FAMILIES:
        if family in listed:
            add(f"| {words} | " + " | ".join(path_cell(by_key[(family, device)]) for device, _, _ in DEVICES) + " |")
    add("")
    on_host = [family for family, _, _ in FAMILIES if by_key[(family, DEVICES[0][0])]["mode"] == "Cpu"]
    rest = [inside for family, _, inside in FAMILIES if family not in listed and family not in on_host]
    host = [inside for family, _, inside in FAMILIES if family in on_host]
    add("Everything else runs on ArrayFire on every device: " + "; ".join(rest) + ".")
    if host:
        text = " and ".join(host)
        add(text[0].upper() + text[1:] + " run on the host on every device, by design.")
    add("")
    add("## What the words mean")
    add("")
    add("- **A provider id** (`cyxwiz.nvidia-cublas-cell`): the provider computes the operation when it is")
    add("  installed and takes the request. The NVIDIA provider comes with the CUDA GPU pack. When a provider")
    add("  is not there, or it declines a request, ArrayFire computes the operation on the same device and the")
    add("  Engine says why: see [When a provider is missing](../concepts/gpu-providers.md#when-a-provider-is-missing).")
    add("- **Experimental**: the provider is in developer builds made with it and in no released package.")
    add("  The Engine shows when it runs and never requires it.")
    add("- **ArrayFire**: ArrayFire computes the operation on the chosen device. This is the designed path,")
    add("  not a fallback.")
    add("- **Promised for**: the request the path is promised for, and from which it holds. A request the")
    add("  provider does not take (see Limits) runs on ArrayFire.")
    add("")
    for device, _, section in DEVICES:
        device_rows = [(words, by_key[(family, device)]) for family, words, _ in FAMILIES
                       if runs_on_provider(by_key[(family, device)])]
        add(f"## {section}")
        add("")
        if not device_rows:
            add("No provider is offered: ArrayFire computes every operation.")
            add("")
            continue
        add("| Operation | Runs on | Promised for | Limits | Checked by | Measured |")
        add("|---|---|---|---|---|---|")
        for words, row in device_rows:
            add(f"| {words} | {path_cell(row)} | {reference_words(row)} | {row['note']} | {evidence(row['parity'])} | "
                f"{evidence(row['benchmark'])} |")
        add("")
        add("Every other operation runs on ArrayFire.")
        add("")
    return "\n".join(out).rstrip("\n") + "\n"


def check() -> list[str]:
    """Why the committed page is not what the table gives; empty when it is."""
    try:
        wanted = render(read_table())
    except (TableError, OSError, KeyError) as e:
        return [f"{GENERATOR}: {e}"]
    if not PAGE.exists():
        return [f"docs/reference/{PAGE.name} is missing: run python {GENERATOR}"]
    if PAGE.read_text(encoding="utf-8").replace("\r\n", "\n") != wanted:
        return [f"docs/reference/{PAGE.name} differs from the registry of record "
                f"(cyxwiz-backend/include/cyxwiz/gpu_execution_modes.h): run python {GENERATOR}"]
    return []


def main() -> int:
    if "--check" in sys.argv:
        problems = check()
        for line in problems:
            print(line)
        if not problems:
            print(f"docs/reference/{PAGE.name} matches the registry of record")
        return 1 if problems else 0
    try:
        text = render(read_table())
    except (TableError, OSError, KeyError) as e:
        print(f"{GENERATOR}: {e}")
        return 1
    PAGE.write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote docs/reference/{PAGE.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
