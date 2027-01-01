#!/usr/bin/env python3
"""Level 2 oracle fixtures (TOFIX228 1.5b): each zoo model trained a few steps
by PyTorch running the Engine's own PyTorch export of the graph.

Input: fixtures/train_trajectory/<model>.py and <model>.json, written by
`test_oracle_train --write-exports <that folder>` (the unstamped export and
the model's spec: input shape, rows, batch size, task).

For each model this script runs the export as a user would:
  1. its setup (everything before the commented example loop): the model,
     the criterion, the optimizer and any scheduler, with the export's
     `total_updates = 1000` placeholder set to this run's update count;
  2. the lazy layers are materialised by one forward pass in eval mode (no
     BatchNorm statistics move) and the starting weights are saved as a
     PyTorch state-dict, <model>_init.pth, which the Engine starts from;
  3. the example training loop, uncommented, runs over the fixture's rows in
     order (one epoch, `num_epochs = 1`); its loader records, before handing
     out each next batch, the step that just finished: the epoch's running
     loss and every parameter and buffer.

A model on a paired speech Data Loader's named pins (the spec's "parts", in
pin order) takes one argument per part, and its target is a padded part (the
spec's "target": durations, a value per real token of the text, 0 after):
the loader hands out each batch as a tuple of the parts, the target and its
lengths, as the export's loop unpacks it, and the running loss weighs each
batch by its real elements, as the Engine's masked mean does. Before
training, the export is held against a model written here from torch's own
modules (named_parts_reference): the same starting weights, the forward's
output and every parameter's gradient within NAMED_PARTS_TOLERANCE, and the
export's masked_loss against the masked mean written here. The first step's
output, loss and gradients (before clipping and the optimizer) are recorded
for the Engine's first step (step_one).

A model with several losses (the spec's "class_target" beside its "target")
has two heads on one encoder: the durations head's masked
loss and a pooled head's Cross Entropy on the speaker, each with its weight.
Its forward returns both predictions; the loop sums each loss times its
weight. It is held against a model written here the same way (the outputs,
every gradient and the weighted loss), and the running loss is each loss's
epoch mean (over its own real elements) times its weight, summed, as the
Engine reports a run with several losses.

A model that gives sound (the spec's "sound_parts") reads a noisy recording's
features and the noisy sound itself and is trained against the clean one. Its
export is held in the same way, against torch's own modules run in float64 on
each recording alone and the losses of generate_sound_loss_fixtures.py.

A model of two encoders that learn matching pairs (the "pairs" of a spec's
"speech_parts") reads the text and the audio, and its loss takes the text again,
as the rows' items. Its export's first step (the output, the loss, every gradient)
is held against torch's own modules in float64, each row of the batch run on its
own, with the scores and the loss of generate_matching_pairs_fixtures.py. Its
last batch is smaller than the others, and the running loss weighs each batch by
its rows.

A spec with "held_rows" (1-D layers on sequence paths: maxima, ReLUs and an
alignment that rounding could tip) takes the first rows, by their seed, on
which the export's own run stays within three quarters of a tolerance when its
start is moved by rounding (rounding_nudge.py); those models run on one thread.

Output: fixtures/train_trajectory_pytorch.json (torch layouts; the Engine
test converts them with its own weight matcher).

    py -3.12 generate_train_trajectory_fixtures.py [--steps N] [--only MODEL...]
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import hashlib
import io
import json
import math
import re
from pathlib import Path
from typing import Any

import torch

from generate_matching_pairs_fixtures import MOST_LOG_SCALE, loss_of_rows, paired, scores_of
from generate_sound_loss_fixtures import si_sdr, stft_loss
from generate_speech_conv_fixtures import Voice
from rounding_nudge import first_seed_that_holds, nudged_apart
from rounding_nudge import record as nudge_record

SCHEMA_VERSION = 1
SEED = 2281
FIXTURES = Path(__file__).resolve().parent.parent / "fixtures"
MODELS_DIR = FIXTURES / "train_trajectory"
DEFAULT_OUTPUT = FIXTURES / "train_trajectory_pytorch.json"
DEFAULT_STEPS = 5
TOLERANCE = {"atol": 2e-5, "rtol": 2e-4, "noise_atol": 1e-3}
NOISE_GRADIENT = 1e-6
LOOP_MARKER = "    # Example training loop:\n"
SETUP_END = "    # TODO: Add your training data here\n"


def plain(tensor: torch.Tensor) -> dict[str, Any]:
    value = tensor.detach().to(torch.float32).contiguous()
    return {"shape": list(value.shape), "values": value.reshape(-1).tolist()}


def state(model: torch.nn.Module) -> dict[str, Any]:
    """Every parameter and float buffer (BatchNorm running statistics), by
    state-dict name; num_batches_tracked is a counter, not compared."""
    return {k: plain(v) for k, v in model.state_dict().items() if v.is_floating_point()}


def split_export(code: str) -> tuple[str, str]:
    """(setup, loop): the script up to the example loop, and the loop with its
    comment marks removed."""
    if SETUP_END not in code or LOOP_MARKER not in code:
        raise ValueError("the export has no example training loop")
    setup = code[: code.index(SETUP_END)]
    loop_lines = []
    for line in code[code.index(LOOP_MARKER) + len(LOOP_MARKER):].splitlines():
        if not line.strip():
            continue
        match = re.match(r"^    # ?(.*)$", line)
        if not match:
            raise ValueError("unexpected line in the example loop: " + line)
        loop_lines.append(match.group(1))
    return setup, "\n".join(loop_lines) + "\n"


IGNORE_INDEX = -100
NAMED_PARTS_TOLERANCE = 1e-5


def make_parts(spec: dict[str, Any],
               generator: torch.Generator) -> tuple[list[torch.Tensor], torch.Tensor, torch.Tensor]:
    """A named-parts model's rows: each part in pin order, then the target
    and its lengths. tokens: ids 1.. up to each row's length (1 to steps),
    then the pad id 0; ids: one id per row. The target, durations: an int
    from 1 to its top on each real token of its part (`of`, the text), 0
    after, with that part's lengths."""
    rows = spec["rows"]
    parts = []
    lengths = {}
    for part in spec["parts"]:
        if part["kind"] == "tokens":
            ids = torch.randint(1, part["ids"], (rows, part["steps"]), generator=generator)
            row_lengths = torch.randint(1, part["steps"] + 1, (rows,), generator=generator)
            ids[torch.arange(part["steps"]).unsqueeze(0) >= row_lengths.unsqueeze(1)] = 0
            parts.append(ids)
            lengths[part["name"]] = row_lengths
        elif part["kind"] == "ids":
            parts.append(torch.randint(0, part["ids"], (rows,), generator=generator))
        else:
            raise ValueError(f"unknown part kind {part['kind']}")
    target = spec["target"]
    if target["kind"] != "durations":
        raise ValueError(f"unknown target kind {target['kind']}")
    of = lengths[target["of"]]
    steps = next(p for p in spec["parts"] if p["name"] == target["of"])["steps"]
    durations = torch.randint(1, target["top"] + 1, (rows, steps), generator=generator)
    durations[torch.arange(steps).unsqueeze(0) >= of.unsqueeze(1)] = 0
    return parts, durations, of


class NamedPartsReference(torch.nn.Module):
    """The text and speaker model from torch's own modules: the text's
    Embedding, a TransformerEncoderLayer that hides the pad keys
    (src_key_padding_mask = text == 0), the speaker's Embedding added to
    every token, a Linear head on each token (one value a token)."""

    def __init__(self, tokens: int, speakers: int, width: int, heads: int, feedforward: int, outputs: int):
        super().__init__()
        self.text = torch.nn.Embedding(tokens, width)
        self.encoder = torch.nn.TransformerEncoderLayer(width, heads, feedforward, dropout=0.0, batch_first=True)
        self.speaker = torch.nn.Embedding(speakers, width)
        self.head = torch.nn.Linear(width, outputs)

    def forward(self, text: torch.Tensor, speaker: torch.Tensor) -> torch.Tensor:
        encoded = self.encoder(self.text(text), src_key_padding_mask=text == 0)
        return self.head(encoded + self.speaker(speaker)[:, None, :])


def masked_mean_reference(output: torch.Tensor, target: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    """MSE over each row's first lengths[b] steps of a [B, T, 1] output
    against a [B, T] target, divided by the real elements."""
    real = (torch.arange(target.shape[1])[None, :] < lengths[:, None]).to(output.dtype)
    return ((output[..., 0] - target) ** 2 * real).sum() / real.sum()


def loss_target(spec: dict[str, Any], target: torch.Tensor) -> torch.Tensor:
    """The target as the loss compares it: log(1 + target) where the loss's
    Targets setting says so, as the export's loop does."""
    return torch.log1p(target.float()) if spec["target"]["log1p"] else target


# The export's module of each node -> the reference's module.
NAMED_PARTS_MODULES = {"Text embedding": "text", "Text encoder": "encoder", "Speaker embedding": "speaker",
                       "Duration head": "head"}


def named_parts_reference(spec: dict[str, Any], model: torch.nn.Module, namespace: dict[str, Any],
                          batch: list[torch.Tensor], target: torch.Tensor, lengths: torch.Tensor) -> dict[str, Any]:
    """The export against NamedPartsReference on one batch, from the same
    weights: the output and every parameter's gradient for a fixed upstream
    gradient, and the export's masked_loss against masked_mean_reference.
    Raises past NAMED_PARTS_TOLERANCE."""
    to_reference = {m["module"]: NAMED_PARTS_MODULES[m["node"]] for m in spec["modules"]}
    text, speaker = spec["parts"]
    renamed = {}
    for name, value in model.state_dict().items():
        module, rest = name.split(".", 1)
        renamed[to_reference[module] + "." + rest] = value
    # The graph's encoder: 2 heads (a different count fails no shape, so it is
    # written here); the widths are the weights'.
    reference = NamedPartsReference(text["ids"], speaker["ids"], renamed["text.weight"].shape[1], 2,
                                    renamed["encoder.linear1.weight"].shape[0], renamed["head.weight"].shape[0])
    reference.load_state_dict(renamed)
    model.train()
    reference.train()
    output = model(*batch)
    expected = reference(*batch)
    upstream = torch.randn(output.shape, generator=torch.Generator().manual_seed(SEED + 2))
    model.zero_grad()
    reference.zero_grad()
    output.backward(upstream)
    expected.backward(upstream)
    gradients = dict(reference.named_parameters())
    output_diff = float((output - expected).abs().max())
    gradient_diff = 0.0
    for name, p in model.named_parameters():
        module, rest = name.split(".", 1)
        gradient_diff = max(gradient_diff, float((p.grad - gradients[to_reference[module] + "." + rest].grad).abs().max()))
    model.zero_grad()
    with torch.no_grad():
        compared = loss_target(spec, target)
        exported_loss = namespace["masked_loss"](namespace["criterion"], expected, compared, lengths,
                                                 spec["target"]["reduction"])
        loss_diff = float((exported_loss - masked_mean_reference(expected, compared, lengths)).abs())
    if max(output_diff, gradient_diff, loss_diff) > NAMED_PARTS_TOLERANCE:
        raise ValueError(f"{spec['model']}: the export differs from torch's own model: output {output_diff}, "
                         f"gradients {gradient_diff}, masked loss {loss_diff}")
    return {"tolerance": NAMED_PARTS_TOLERANCE, "output": plain(expected), "upstream": plain(upstream),
            "output_max_abs": output_diff, "gradient_max_abs": gradient_diff, "loss_max_abs": loss_diff}


def first_step(spec: dict[str, Any], model: torch.nn.Module, namespace: dict[str, Any], batch: list[torch.Tensor],
               target: torch.Tensor, lengths: torch.Tensor) -> dict[str, Any]:
    """The example loop's first forward and backward from the starting
    weights, before clipping and the optimizer: the output, the loss and
    every parameter's gradient."""
    model.train()
    model.zero_grad()
    output = model(*batch)
    loss = namespace["masked_loss"](namespace["criterion"], output, loss_target(spec, target), lengths,
                                    spec["target"]["reduction"])
    loss.backward()
    record = {"output": plain(output), "loss": float(loss.detach()),
              "gradients": {name: plain(p.grad) for name, p in model.named_parameters()}}
    model.zero_grad()
    return record


def make_rows(spec: dict[str, Any], generator: torch.Generator) -> tuple[torch.Tensor, torch.Tensor | None]:
    rows = spec["rows"]
    if spec["task"] == "token_classification":
        # Up to input_shape[0] tokens a row (ids 1..), then padding: token 0,
        # label IGNORE_INDEX (the Engine's sequence batcher pads the same way).
        width = spec["input_shape"][0]
        x = torch.randint(1, spec["token_ids"], (rows, width), generator=generator)
        y = torch.randint(0, spec["classes"], (rows, width), generator=generator)
        lengths = torch.randint(width // 2, width + 1, (rows,), generator=generator)
        pad = torch.arange(width).unsqueeze(0) >= lengths.unsqueeze(1)
        x[pad] = 0
        y[pad] = IGNORE_INDEX
        return x.to(torch.float32), y
    if spec.get("token_padding"):
        # A padded token table (TOFIX242 2.5f): ids 1.. up to each row's length (1 to input_shape[0]), then 0, and
        # one row of pads only; the export counts the lengths from the ids (clamped to 1) and packs the rows.
        width = spec["input_shape"][0]
        x = torch.randint(1, spec["token_ids"], (rows, width), generator=generator)
        lengths = torch.randint(1, width + 1, (rows,), generator=generator)
        lengths[3] = 0
        x[torch.arange(width).unsqueeze(0) >= lengths.unsqueeze(1)] = 0
        return x.to(torch.float32), torch.randint(0, spec["classes"], (rows,), generator=generator)
    if spec.get("token_ids"):  # token ids: the Engine reads them as numbers, torch as integers
        x = torch.randint(0, spec["token_ids"], (rows, *spec["input_shape"]), generator=generator).to(torch.float32)
    else:
        x = torch.randn(rows, *spec["input_shape"], generator=generator)
    if spec["task"] == "own_input":  # the rows are their own target
        return x, None
    if spec["task"] == "classification":
        y = torch.randint(0, spec["classes"], (rows,), generator=generator)
    else:
        y = torch.randn(rows, generator=generator)
    return x, y


class RecordingLoader:
    """The example loop's train_loader: the rows in order, batch by batch.
    Before each next batch (and at the end) it records the step just done.
    `x` a list of parts: each batch is the parts' rows and the target, a
    tuple in the parts' order, then the target's `lengths` when it has them
    (a padded target). `y` None: a batch is its rows alone."""

    def __init__(self, x, y, batch_size, namespace, steps, token_weighted=False, lengths=None):
        self.x, self.y, self.batch_size = x, y, batch_size
        self.namespace, self.steps = namespace, steps
        # A token task's running loss weights each batch by its real tokens,
        # as the Engine's sequence epoch reports it; a padded target's by its
        # real elements (one value a step), as the Engine's masked mean.
        self.token_weighted = token_weighted
        self.lengths = lengths
        self.batch = 0
        self.records: list[dict[str, Any]] = []
        self.losses: list[float] = []
        self.weights: list[float] = []
        self.grad_max: dict[str, torch.Tensor] = {}  # each element's largest |gradient| so far

    def record(self):
        loss = self.namespace["loss"]
        self.losses.append(float(loss.detach()))
        lo = (self.batch - 1) * self.batch_size
        if self.lengths is not None:
            self.weights.append(float(self.lengths[lo:lo + self.batch_size].sum()))
        elif self.token_weighted:
            self.weights.append(float((self.y[lo:lo + self.batch_size] != IGNORE_INDEX).sum()))
        else:
            self.weights.append(1.0)
        for name, p in self.namespace["model"].named_parameters():
            g = p.grad.detach().abs() if p.grad is not None else torch.zeros_like(p)
            self.grad_max[name] = torch.maximum(self.grad_max[name], g) if name in self.grad_max else g
        self.records.append({
            "step": len(self.records) + 1,
            "batch_loss": self.losses[-1],
            "running_loss": sum(l * w for l, w in zip(self.losses, self.weights)) / sum(self.weights),
            "parameters": state(self.namespace["model"]),
        })

    def __iter__(self):
        parts = self.x if isinstance(self.x, list) else None
        batches = (parts[0] if parts else self.x).shape[0] // self.batch_size
        for b in range(min(batches, self.steps)):
            if b > 0:
                self.record()
            self.batch = b + 1
            lo = b * self.batch_size
            if parts and self.lengths is not None:
                yield (*(p[lo:lo + self.batch_size] for p in parts), self.y[lo:lo + self.batch_size],
                       self.lengths[lo:lo + self.batch_size])
            elif parts:
                yield (*(p[lo:lo + self.batch_size] for p in parts), self.y[lo:lo + self.batch_size])
            elif self.y is None:
                yield (self.x[lo:lo + self.batch_size],)
            else:
                yield self.x[lo:lo + self.batch_size], self.y[lo:lo + self.batch_size]
        self.record()


def fresh_export(setup: str, name: str, first: list[torch.Tensor],
                 start: dict[str, torch.Tensor]) -> dict[str, Any]:
    """The export's setup run again, quietly, its model holding `start`."""
    namespace: dict[str, Any] = {"__name__": "__main__"}
    with contextlib.redirect_stdout(io.StringIO()), torch.no_grad():
        exec(compile(setup, f"{name}.py (setup)", "exec"), namespace)
        namespace["model"].eval()(*first)  # materialises the lazy layers
        namespace["model"].train().load_state_dict(start)
    return namespace


def recorded(records: list[dict[str, Any]]) -> dict[int, dict[str, torch.Tensor]]:
    return {r["step"]: {n: torch.tensor(p["values"], dtype=torch.float32) for n, p in r["parameters"].items()}
            for r in records}


@contextlib.contextmanager
def same_threads():
    """first_seed_that_holds leaves one thread; the other models' runs keep theirs."""
    threads = torch.get_num_threads()
    try:
        yield
    finally:
        torch.set_num_threads(threads)


def hold_rows(name: str, spec: dict[str, Any], setup: str, loop: str, model: torch.nn.Module,
              steps: int) -> tuple[torch.Tensor, torch.Tensor, float]:
    """The first rows the export trains alike on from a nudged start, and how
    far apart the nudges take it."""
    size, start = spec["batch_size"], {n: v.clone() for n, v in model.state_dict().items()}
    weights = {n: p.detach().clone() for n, p in model.named_parameters()}

    def attempt(seed: int):
        x, y = make_rows(spec, torch.Generator().manual_seed(seed))
        torch_x = x.long() if spec.get("token_ids") else x

        def train(moved: dict[str, torch.Tensor]) -> dict[int, dict[str, torch.Tensor]]:
            namespace = fresh_export(setup, name, [torch_x[:size]], {**start, **moved})
            loader = RecordingLoader(torch_x, y, size, namespace, steps)
            namespace.update({"train_loader": loader, "num_epochs": 1})
            exec(compile(loop, f"{name}.py (example loop)", "exec"), namespace)
            return recorded(loader.records)

        return (x, y), nudged_apart(train, weights, train(weights), TOLERANCE)

    _, (x, y), apart = first_seed_that_holds(SEED + 1, attempt)
    return x, y, apart


def run_model(name: str, steps: int) -> dict[str, Any]:
    with same_threads():
        return run_one_model(name, steps)


def run_one_model(name: str, steps: int) -> dict[str, Any]:
    code = (MODELS_DIR / f"{name}.py").read_text(encoding="utf-8").replace("\r\n", "\n")
    spec = json.loads((MODELS_DIR / f"{name}.json").read_text(encoding="utf-8"))
    # A speech-parts model's last batch may be smaller.
    batches = spec["rows"] / spec["batch_size"]
    if (math.ceil(batches) if spec.get("speech_parts") else math.floor(batches)) < spec.get("steps", steps):
        raise ValueError(f"{name}: {spec['rows']} rows are fewer than {spec.get('steps', steps)} batches")
    setup, loop = split_export(code)
    setup = setup.replace("total_updates = 1000  #", f"total_updates = {steps}  #")

    torch.manual_seed(SEED)
    namespace: dict[str, Any] = {"__name__": "__main__"}
    exec(compile(setup, f"{name}.py (setup)", "exec"), namespace)
    model = namespace["model"]
    if spec.get("speech_parts"):
        return run_speech_parts(name, spec, code, setup, loop, namespace)
    if spec.get("sound_parts"):
        return run_sound_parts(name, spec, code, setup, loop, namespace)
    if spec.get("class_target"):
        return run_two_heads(name, spec, code, loop, namespace, steps)
    if spec.get("parts"):
        return run_named_parts(name, spec, code, loop, namespace, steps)
    x, y = make_rows(spec, torch.Generator().manual_seed(SEED + 1))

    # Image rows are [H, W, C] for the Engine; torch takes images channels
    # first, as image data reaches a torch model.
    torch_x = x.permute(0, 3, 1, 2).contiguous() if spec.get("image_rows") else x
    if spec.get("token_ids"):
        torch_x = x.long()
    model.eval()
    with torch.no_grad():
        model(torch_x[: spec["batch_size"]])  # materialises the lazy layers
    model.train()
    init_name = f"{name}_init.pth"
    torch.save({k: v.detach().clone() for k, v in model.state_dict().items()}, MODELS_DIR / init_name)
    apart = None
    if spec.get("held_rows"):
        x, y, apart = hold_rows(name, spec, setup, loop, model, steps)
        torch_x = x.long() if spec.get("token_ids") else x

    loader = RecordingLoader(torch_x, y, spec["batch_size"], namespace, steps,
                             token_weighted=spec["task"] == "token_classification")
    namespace.update({"train_loader": loader, "num_epochs": 1})
    exec(compile(loop, f"{name}.py (example loop)", "exec"), namespace)
    # Elements no gradient reaches (|g| < NOISE_GRADIENT at every step: a key
    # bias softmax ignores, a bias a BatchNorm takes the mean of): only
    # rounding noise moves them, which Adam / RMSprop scale up to steps; the
    # Engine test holds them to an absolute bound.
    noise_mask = noise_mask_of(loader)
    print(f"{name}: {len(loader.records)} steps, loss {loader.losses[0]:.6f} -> {loader.losses[-1]:.6f}, "
          f"noise-driven {sorted(noise_mask)}")
    return {
        "name": name,
        "summary": spec["summary"],
        "export_sha256": hashlib.sha256(code.encode("utf-8")).hexdigest(),
        "task": spec["task"],
        **{flag: True for flag in ("token_padding", "window_rows") if spec.get(flag)},
        "classes": spec["classes"],
        "rows": steps * spec["batch_size"],
        "batch_size": spec["batch_size"],
        "init_weights": init_name,
        "x": plain(x[: steps * spec["batch_size"]].reshape(steps * spec["batch_size"], -1)),
        **({"y": y[: steps * spec["batch_size"]].tolist()} if y is not None else {}),
        **({"nudged": nudge_record(apart)} if apart is not None else {}),
        "steps": loader.records,
        "noise_mask": noise_mask,
    }


def noise_mask_of(loader: RecordingLoader) -> dict[str, Any]:
    noise_mask = {}
    for pname, g in loader.grad_max.items():
        mask = (g < NOISE_GRADIENT).to(torch.float32)
        if mask.any():
            noise_mask[pname] = plain(mask)
    return noise_mask


def run_named_parts(name: str, spec: dict[str, Any], code: str, loop: str, namespace: dict[str, Any],
                    steps: int) -> dict[str, Any]:
    """A model on named pins: the parts as the forward's arguments, the
    export against torch's own model, the first step, then the example loop
    over tuples of the parts, the padded target and its lengths."""
    model = namespace["model"]
    parts, target, lengths = make_parts(spec, torch.Generator().manual_seed(SEED + 1))
    size = spec["batch_size"]
    first = [p[:size] for p in parts]
    model.eval()
    with torch.no_grad():
        model(*first)  # materialises the lazy layers
    model.train()
    init_name = f"{name}_init.pth"
    torch.save({k: v.detach().clone() for k, v in model.state_dict().items()}, MODELS_DIR / init_name)
    reference = named_parts_reference(spec, model, namespace, first, target[:size], lengths[:size])
    step_one = first_step(spec, model, namespace, first, target[:size], lengths[:size])

    loader = RecordingLoader(parts, target, size, namespace, steps, lengths=lengths)
    namespace.update({"train_loader": loader, "num_epochs": 1})
    exec(compile(loop, f"{name}.py (example loop)", "exec"), namespace)
    noise_mask = noise_mask_of(loader)
    print(f"{name}: {len(loader.records)} steps, loss {loader.losses[0]:.6f} -> {loader.losses[-1]:.6f}, "
          f"against torch's own model: output {reference['output_max_abs']:.2e}, gradients "
          f"{reference['gradient_max_abs']:.2e}, masked loss {reference['loss_max_abs']:.2e}, "
          f"noise-driven {sorted(noise_mask)}")
    rows = steps * size
    return {
        "name": name,
        "summary": spec["summary"],
        "export_sha256": hashlib.sha256(code.encode("utf-8")).hexdigest(),
        "task": spec["task"],
        "rows": rows,
        "batch_size": size,
        "init_weights": init_name,
        "parts": {part["name"]: plain(p[:rows]) for part, p in zip(spec["parts"], parts)},
        "target": {"name": spec["target"]["name"], "values": plain(target[:rows]), "lengths": lengths[:rows].tolist()},
        "reference": reference,
        "step_one": step_one,
        "steps": loader.records,
        "noise_mask": noise_mask,
    }


class TwoHeadsReference(torch.nn.Module):
    """Two heads on one text encoder from torch's own modules: the text's
    Embedding, a TransformerEncoderLayer that hides the pad keys, a Linear
    head on each token (the durations) and, on the mean over each row's real
    tokens, a Linear of the class scores (the speaker)."""

    def __init__(self, tokens: int, width: int, heads: int, feedforward: int, classes: int):
        super().__init__()
        self.text = torch.nn.Embedding(tokens, width)
        self.encoder = torch.nn.TransformerEncoderLayer(width, heads, feedforward, dropout=0.0, batch_first=True)
        self.head = torch.nn.Linear(width, 1)
        self.scores = torch.nn.Linear(width, classes)

    def forward(self, text: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        pad = text == 0
        encoded = self.encoder(self.text(text), src_key_padding_mask=pad)
        real = (~pad).to(encoded.dtype)[..., None]
        pooled = (encoded * real).sum(dim=1) / real.sum(dim=1).clamp(min=1)
        return self.head(encoded), self.scores(pooled)


TWO_HEADS_MODULES = {"Text embedding": "text", "Text encoder": "encoder", "Duration head": "head",
                     "Speaker scores": "scores"}


def two_heads_loss(spec: dict[str, Any], namespace: dict[str, Any], outputs, target: torch.Tensor,
                   lengths: torch.Tensor, classes: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """The loop's loss from the export's own criteria: each loss, and their
    sum times each weight."""
    durations = namespace["masked_loss"](namespace["criterion_" + spec["target"]["name"]], outputs[0],
                                         loss_target(spec, target), lengths, spec["target"]["reduction"])
    speaker = namespace["criterion_" + spec["class_target"]["name"]](outputs[1], classes)
    parts = [durations, speaker]
    return spec["target"]["weight"] * durations + spec["class_target"]["weight"] * speaker, parts


def two_heads_reference(spec: dict[str, Any], model: torch.nn.Module, namespace: dict[str, Any], text: torch.Tensor,
                        target: torch.Tensor, lengths: torch.Tensor, classes: torch.Tensor) -> dict[str, Any]:
    """The export against TwoHeadsReference on one batch, from the same
    weights: both outputs and every parameter's gradient for fixed upstream
    gradients, and the export's weighted loss against the one written here.
    Raises past NAMED_PARTS_TOLERANCE."""
    to_reference = {m["module"]: TWO_HEADS_MODULES[m["node"]] for m in spec["modules"]}
    renamed = {}
    for name, value in model.state_dict().items():
        module, rest = name.split(".", 1)
        renamed[to_reference[module] + "." + rest] = value
    reference = TwoHeadsReference(spec["parts"][0]["ids"], renamed["text.weight"].shape[1], 2,
                                  renamed["encoder.linear1.weight"].shape[0], renamed["scores.weight"].shape[0])
    reference.load_state_dict(renamed)
    model.train()
    reference.train()
    outputs = model(text)
    expected = reference(text)
    generator = torch.Generator().manual_seed(SEED + 2)
    upstream = [torch.randn(o.shape, generator=generator) for o in expected]
    model.zero_grad()
    reference.zero_grad()
    torch.autograd.backward(list(outputs), upstream)
    torch.autograd.backward(list(expected), upstream)
    gradients = dict(reference.named_parameters())
    output_diff = max(float((o - e).abs().max()) for o, e in zip(outputs, expected))
    gradient_diff = 0.0
    for name, p in model.named_parameters():
        module, rest = name.split(".", 1)
        gradient_diff = max(gradient_diff, float((p.grad - gradients[to_reference[module] + "." + rest].grad).abs().max()))
    model.zero_grad()
    with torch.no_grad():
        exported_loss, _ = two_heads_loss(spec, namespace, expected, target, lengths, classes)
        written = (spec["target"]["weight"] * masked_mean_reference(expected[0], loss_target(spec, target), lengths)
                   + spec["class_target"]["weight"] * torch.nn.functional.cross_entropy(expected[1], classes))
        loss_diff = float((exported_loss - written).abs())
    if max(output_diff, gradient_diff, loss_diff) > NAMED_PARTS_TOLERANCE:
        raise ValueError(f"{spec['model']}: the export differs from torch's own model: outputs {output_diff}, "
                         f"gradients {gradient_diff}, weighted loss {loss_diff}")
    return {"tolerance": NAMED_PARTS_TOLERANCE, "outputs": [plain(e) for e in expected],
            "upstream": [plain(u) for u in upstream], "output_max_abs": output_diff, "gradient_max_abs": gradient_diff,
            "loss_max_abs": loss_diff}


class TwoHeadsLoader(RecordingLoader):
    """The loop's train_loader for two heads: each batch is the text, the
    durations and their lengths, then the speaker, as the export's loop
    unpacks it. The running loss is each loss's mean over the epoch so far
    (the durations over their real elements, the speaker over the rows)
    times its weight, summed."""

    def __init__(self, text, target, classes, batch_size, namespace, steps, lengths, weights, parts):
        super().__init__([text], target, batch_size, namespace, steps, lengths=lengths)
        self.classes, self.loss_weights, self.parts = classes, weights, parts
        self.part_losses: list[list[float]] = []
        self.part_counts: list[list[float]] = []

    def record(self):
        lo = (self.batch - 1) * self.batch_size
        self.part_losses.append([float(v.detach()) for v in self.parts])
        self.part_counts.append([float(self.lengths[lo:lo + self.batch_size].sum()),
                                 float(min(self.batch_size, self.classes.shape[0] - lo))])
        running = 0.0
        for i, weight in enumerate(self.loss_weights):
            total = sum(l[i] * c[i] for l, c in zip(self.part_losses, self.part_counts))
            running += weight * total / sum(c[i] for c in self.part_counts)
        loss = self.namespace["loss"]
        self.losses.append(float(loss.detach()))
        for name, p in self.namespace["model"].named_parameters():
            g = p.grad.detach().abs() if p.grad is not None else torch.zeros_like(p)
            self.grad_max[name] = torch.maximum(self.grad_max[name], g) if name in self.grad_max else g
        self.records.append({
            "step": len(self.records) + 1,
            "batch_loss": self.losses[-1],
            "batch_losses": self.part_losses[-1],
            "running_loss": running,
            "parameters": state(self.namespace["model"]),
        })

    def __iter__(self):
        text = self.x[0]
        batches = text.shape[0] // self.batch_size
        for b in range(min(batches, self.steps)):
            if b > 0:
                self.record()
            self.batch = b + 1
            lo = b * self.batch_size
            yield (text[lo:lo + self.batch_size], self.y[lo:lo + self.batch_size],
                   self.lengths[lo:lo + self.batch_size], self.classes[lo:lo + self.batch_size])
        self.record()


def run_two_heads(name: str, spec: dict[str, Any], code: str, loop: str, namespace: dict[str, Any],
                  steps: int) -> dict[str, Any]:
    """Two heads on one encoder: the text as the forward's argument, the
    durations (masked) and the speaker (Cross Entropy) as targets; the
    export against torch's own model, the first step, then the loop."""
    model = namespace["model"]
    generator = torch.Generator().manual_seed(SEED + 1)
    parts, target, lengths = make_parts(spec, generator)
    classes = torch.randint(0, spec["class_target"]["ids"], (spec["rows"],), generator=generator)
    text = parts[0]
    size = spec["batch_size"]
    model.eval()
    with torch.no_grad():
        model(text[:size])  # materialises the lazy layers
    model.train()
    init_name = f"{name}_init.pth"
    torch.save({k: v.detach().clone() for k, v in model.state_dict().items()}, MODELS_DIR / init_name)
    reference = two_heads_reference(spec, model, namespace, text[:size], target[:size], lengths[:size],
                                    classes[:size])
    # The first step: the loop's loss from the starting weights, before
    # clipping and the optimizer.
    model.train()
    model.zero_grad()
    outputs = model(text[:size])
    loss, losses = two_heads_loss(spec, namespace, outputs, target[:size], lengths[:size], classes[:size])
    loss.backward()
    step_one = {"outputs": [plain(o) for o in outputs], "losses": [float(l.detach()) for l in losses],
                "loss": float(loss.detach()),
                "gradients": {n: plain(p.grad) for n, p in model.named_parameters()}}
    model.zero_grad()

    # The loop's criteria record each batch's losses for the running loss.
    recorded: list[torch.Tensor] = [torch.zeros(()), torch.zeros(())]
    masked_loss = namespace["masked_loss"]
    speaker_criterion = namespace["criterion_" + spec["class_target"]["name"]]

    def recording_masked_loss(*args, **kwargs):
        recorded[0] = masked_loss(*args, **kwargs)
        return recorded[0]

    def recording_speaker(*args, **kwargs):
        recorded[1] = speaker_criterion(*args, **kwargs)
        return recorded[1]

    namespace["masked_loss"] = recording_masked_loss
    namespace["criterion_" + spec["class_target"]["name"]] = recording_speaker
    loader = TwoHeadsLoader(text, target, classes, size, namespace, steps, lengths,
                            [spec["target"]["weight"], spec["class_target"]["weight"]], recorded)
    namespace.update({"train_loader": loader, "num_epochs": 1})
    exec(compile(loop, f"{name}.py (example loop)", "exec"), namespace)
    noise_mask = noise_mask_of(loader)
    print(f"{name}: {len(loader.records)} steps, loss {loader.losses[0]:.6f} -> {loader.losses[-1]:.6f}, "
          f"against torch's own model: outputs {reference['output_max_abs']:.2e}, gradients "
          f"{reference['gradient_max_abs']:.2e}, weighted loss {reference['loss_max_abs']:.2e}, "
          f"noise-driven {sorted(noise_mask)}")
    rows = steps * size
    return {
        "name": name,
        "summary": spec["summary"],
        "export_sha256": hashlib.sha256(code.encode("utf-8")).hexdigest(),
        "task": spec["task"],
        "rows": rows,
        "batch_size": size,
        "init_weights": init_name,
        "parts": {spec["parts"][0]["name"]: plain(text[:rows]),
                  spec["class_target"]["name"]: plain(classes[:rows])},
        "target": {"name": spec["target"]["name"], "values": plain(target[:rows]), "lengths": lengths[:rows].tolist()},
        "losses": [{"name": spec["target"]["name"], "weight": spec["target"]["weight"]},
                   {"name": spec["class_target"]["name"], "weight": spec["class_target"]["weight"]}],
        "reference": reference,
        "step_one": step_one,
        "steps": loader.records,
        "noise_mask": noise_mask,
    }


# ---------------------------------------------------------------- speech parts --
# The models on a paired speech set's parts whose layers make lengths or
# targets (the spec's "speech_parts"): a Length Regulator (the frames' lengths
# it makes, read by the layers after it), a Monotonic Alignment (the
# durations it makes, the target of a duration loss), a voice model with
# both and Conv1D blocks on the characters and the frames, and a Duration
# Average on the recordings' pitch (each character's mean over its voiced
# frames, the target of a pitch loss); and two encoders that learn matching
# pairs, a Paired Embeddings on their ends. The loader hands out
# each batch as the export's loop unpacks it, by name: the text (pad 0), the
# durations (with the text's lengths) and the audio's features padded to the
# batch's longest recording, with each recording's frames. Every loss but the
# matching pairs' is masked; the running loss is each loss's epoch mean over its own real
# elements times its weight, summed. The run is longer than the zoo's (the
# spec's "steps") and held to its own tolerance (the spec's "tolerance").

SPEECH_PARTS_TOLERANCE = 1e-5
LOG_2PI = math.log(2.0 * math.pi)


def make_speech_parts(spec: dict[str, Any]) -> dict[str, torch.Tensor]:
    """The rows: text ids 1.. up to each row's length (1 to steps), then 0,
    no id twice in a row (two equal means side by side tie the alignment's
    choices, which rounding would then pick); durations 1 to top on each
    real token, 0 after; the audio's features, each recording as many frames
    as its row's durations sum to, a frame the template of its character's
    id (scaled) plus noise, padded with 0. Each [row, earlier] of
    "repeated_texts" says the earlier row's text again, in another recording."""
    parts = spec["speech_parts"]
    generator = torch.Generator().manual_seed(SEED + parts["data_seed"])
    rows, text = spec["rows"], parts["text"]
    ids = torch.randint(1, text["ids"], (rows, text["steps"]), generator=generator)
    shifts = torch.randint(1, text["ids"] - 1, (rows, text["steps"]), generator=generator)
    for t in range(1, text["steps"]):
        ids[:, t] = 1 + (ids[:, t - 1] - 1 + shifts[:, t]) % (text["ids"] - 1)
    text_lengths = torch.randint(1, text["steps"] + 1, (rows,), generator=generator)
    for row, earlier in parts.get("repeated_texts", []):
        ids[row], text_lengths[row] = ids[earlier], text_lengths[earlier]
    real = torch.arange(text["steps"])[None, :] < text_lengths[:, None]
    ids[~real] = 0
    durations = torch.randint(1, parts["durations_top"] + 1, (rows, text["steps"]), generator=generator)
    durations[~real] = 0
    audio = parts["audio"]
    templates = torch.randn(text["ids"], audio["bins"], generator=generator) * audio["scale"]
    frames = durations.sum(1)
    features = torch.zeros(rows, int(frames.max()), audio["bins"])
    for b in range(rows):
        token_of_frame = torch.repeat_interleave(ids[b, : text_lengths[b]], durations[b, : text_lengths[b]])
        noise = torch.randn(int(frames[b]), audio["bins"], generator=generator) * audio["noise"]
        features[b, : frames[b]] = templates[token_of_frame] + noise
    data = {"text": ids, "text_lengths": text_lengths, "durations": durations, "audio": features,
            "audio_lengths": frames}
    if "speakers" in parts:
        data["speaker"] = torch.randint(0, parts["speakers"], (rows,), generator=generator)
    if "pitch" in parts:
        # A value per frame, voiced or not, as the Engine's Pitch gives them: 0
        # where unvoiced and past the recording.
        real_frames = torch.arange(features.shape[1])[None, :] < frames[:, None]
        voiced = (torch.rand(rows, features.shape[1], generator=generator) < parts["pitch"]["voiced"]) & real_frames
        values = torch.randn(rows, features.shape[1], generator=generator) * parts["pitch"]["scale"]
        data["pitch"] = torch.where(voiced, values, 0.0)[..., None]
        data["voiced"] = voiced.float()[..., None]
    return data


def speech_batch(data: dict[str, torch.Tensor], lo: int, size: int) -> dict[str, torch.Tensor]:
    """One batch by the names the export's loop unpacks: the audio cut to the
    batch's longest recording (the Engine's speech batcher pads each batch
    to its own longest row)."""
    hi = lo + size
    audio_lengths = data["audio_lengths"][lo:hi]
    longest = int(audio_lengths.max())
    return {"text": data["text"][lo:hi], "durations": data["durations"][lo:hi],
            "durations_lengths": data["text_lengths"][lo:hi],
            "audio": data["audio"][lo:hi, :longest].contiguous(), "audio_lengths": audio_lengths,
            **{part: data[part][lo:hi, :longest].contiguous() for part in ("pitch", "voiced") if part in data},
            **({"speaker": data["speaker"][lo:hi]} if "speaker" in data else {})}


def loop_names(loop: str) -> tuple[list[str], list[str], list[str]]:
    """(unpacked, returned, body): the names the loop unpacks each batch
    into, the names it gives the forward's results, and its body's lines
    (dedented), up to its optimizer step."""
    unpacked = re.search(r"for batch_idx, \((.*)\) in enumerate\(train_loader\):", loop)
    returned = re.search(r"^\s*(.*) = model\(", loop, re.M)
    if not unpacked or not returned:
        raise ValueError("the example loop has no batch unpacking or no model call")
    lines = loop.splitlines()
    at = next(i for i, line in enumerate(lines) if "in enumerate(train_loader):" in line)
    body = [line[8:] for line in lines[at + 1:]]
    return ([n.strip() for n in unpacked.group(1).split(",")], [n.strip() for n in returned.group(1).split(",")],
            body)


def mas_with_margin(score: Any, tokens: int, frames: int) -> tuple[list[int], float]:
    """Monotonic alignment search in float64 on one row's [frames, tokens]
    score (VITS: start on the first token, end on the last at the last
    frame, at most one token a frame, a tie stays), written apart from the
    export's: each token's frames, and the smallest |Q(j-1, t-1) - Q(j-1, t)|
    of the decisions the path reads (a forced move has none)."""
    import numpy as np
    s = np.asarray(score, dtype=np.float64)[:frames, :tokens]
    off = -np.inf
    q = np.full((frames, tokens), off)
    q[0, 0] = s[0, 0]
    for j in range(1, frames):
        for t in range(min(tokens, j + 1)):
            stay = q[j - 1, t]
            move = q[j - 1, t - 1] if t > 0 else off
            q[j, t] = s[j, t] + max(stay, move)
    durations = [0] * tokens
    margin = float("inf")
    t = tokens - 1
    for j in range(frames - 1, -1, -1):
        durations[t] += 1
        if j == 0 or t == 0:
            continue
        stay, move = q[j - 1, t], q[j - 1, t - 1]
        if stay == off:  # t > j - 1: the path must move
            t -= 1
            continue
        margin = min(margin, abs(move - stay))
        if move > stay:
            t -= 1
    return durations, margin


def aligner_reference(means: torch.Tensor, frames: torch.Tensor, text_lengths: torch.Tensor,
                      audio_lengths: torch.Tensor) -> tuple[torch.Tensor, float]:
    """The durations of a batch by mas_with_margin on the float64 score of
    unit-variance Gaussians, and the batch's smallest decision margin."""
    mu, y = means.detach().double(), frames.detach().double()
    score = -0.5 * ((y[:, :, None, :] - mu[:, None, :, :]) ** 2).sum(-1) - 0.5 * mu.shape[2] * LOG_2PI
    durations = torch.zeros(mu.shape[0], mu.shape[1], dtype=torch.long)
    margin = float("inf")
    for b in range(mu.shape[0]):
        row, row_margin = mas_with_margin(score[b].numpy(), int(text_lengths[b]), int(audio_lengths[b]))
        durations[b, : len(row)] = torch.tensor(row)
        margin = min(margin, row_margin)
    return durations, margin


def regulate(encodings: torch.Tensor, durations: torch.Tensor, frames: int) -> torch.Tensor:
    """Each token's vector repeated by its durations (torch's own
    repeat_interleave), padded with 0 to `frames`."""
    out = torch.zeros(encodings.shape[0], frames, encodings.shape[2])
    for b in range(encodings.shape[0]):
        row = torch.repeat_interleave(encodings[b], durations[b].long(), dim=0)
        out[b, : row.shape[0]] = row
    return out


class RegulatorReference(torch.nn.Module):
    """The Length Regulator model from torch's own modules: the text's
    Embedding and TransformerEncoderLayer (pad keys hidden), a Linear
    duration head, the encodings repeated by the durations
    (repeat_interleave), a TransformerEncoderLayer over the frames (keys
    past each row's sum of durations hidden) and a Linear frames head."""

    def __init__(self, tokens: int, width: int, heads: int, feedforward: int, bins: int):
        super().__init__()
        self.text = torch.nn.Embedding(tokens, width)
        self.encoder = torch.nn.TransformerEncoderLayer(width, heads, feedforward, dropout=0.0, batch_first=True)
        self.head = torch.nn.Linear(width, 1)
        self.frame_encoder = torch.nn.TransformerEncoderLayer(width, heads, feedforward, dropout=0.0,
                                                              batch_first=True)
        self.frames = torch.nn.Linear(width, bins)

    def forward(self, text: torch.Tensor, durations: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        encoded = self.encoder(self.text(text), src_key_padding_mask=text == 0)
        lengths = durations.sum(1)
        frames = regulate(encoded, durations, int(lengths.max()))
        padding = torch.arange(frames.shape[1])[None, :] >= lengths[:, None]
        return self.frames(self.frame_encoder(frames, src_key_padding_mask=padding)), self.head(encoded)


class AlignerReference(torch.nn.Module):
    """The aligner model from torch's own modules: the text's Embedding, a
    Linear means head and a Linear duration head on it; the durations by
    mas_with_margin; the means and the embeddings repeated by them
    (repeat_interleave), the latter through a Linear frames head."""

    def __init__(self, tokens: int, width: int, bins: int):
        super().__init__()
        self.text = torch.nn.Embedding(tokens, width)
        self.means = torch.nn.Linear(width, bins)
        self.head = torch.nn.Linear(width, 1)
        self.frames = torch.nn.Linear(width, bins)

    def forward(self, text: torch.Tensor, audio: torch.Tensor, audio_lengths: torch.Tensor):
        embedded = self.text(text)
        means = self.means(embedded)
        durations, _ = aligner_reference(means, audio, (text != 0).sum(1).clamp(min=1), audio_lengths)
        frames = audio.shape[1]
        return (self.frames(regulate(embedded, durations, frames)), regulate(means, durations, frames),
                self.head(embedded), durations)


class PitchReference(AlignerReference):
    """The aligner model with the recordings' pitch: each character's mean
    over its voiced frames (0 without one), a value at a time; it through a
    Conv1d on each row's own characters and added to the embeddings the
    decoder repeats; a Linear pitch head on the embeddings."""

    def __init__(self, tokens: int, width: int, bins: int):
        super().__init__(tokens, width, bins)
        self.pitch_head = torch.nn.Linear(width, 1)
        self.pitch_conv = torch.nn.Conv1d(1, width, 3, padding=1)

    def forward(self, text: torch.Tensor, audio: torch.Tensor, pitch: torch.Tensor, voiced: torch.Tensor,
                audio_lengths: torch.Tensor):
        embedded = self.text(text)
        means = self.means(embedded)
        text_lengths = (text != 0).sum(1).clamp(min=1)
        durations, _ = aligner_reference(means, audio, text_lengths, audio_lengths)
        average = torch.zeros(*text.shape, 1)
        for b in range(text.shape[0]):
            first = 0
            for t, count in enumerate(durations[b].tolist()):
                heard = [float(pitch[b, f, 0]) for f in range(first, first + count) if voiced[b, f, 0]]
                average[b, t, 0] = math.fsum(heard) / len(heard) if heard else 0.0
                first += count
        shaped = []
        for b in range(text.shape[0]):
            own = int(text_lengths[b])
            row = self.pitch_conv(average[b, :own, 0][None, :])
            shaped.append(torch.nn.functional.pad(row, (0, text.shape[1] - own)).transpose(0, 1))
        frames = audio.shape[1]
        return (self.frames(regulate(embedded + torch.stack(shaped), durations, frames)),
                regulate(means, durations, frames), self.head(embedded), self.pitch_head(embedded), durations, average)


class VoiceReference(Voice):
    """The voice model of generate_speech_conv_fixtures.py, one recording at a
    time cut to its own characters and frames, its text table the graph's; the
    durations by mas_with_margin. The outputs are put back into the batch, 0
    past each recording."""

    def __init__(self, tokens: int):
        super().__init__()
        self["Text embedding"] = torch.nn.Embedding(tokens, self["Text embedding"].embedding_dim)

    def forward(self, text, speaker, audio, audio_lengths):
        rows, steps, frames, bins = *text.shape, *audio.shape[1:]
        mel, prior = audio.new_zeros(rows, frames, bins), audio.new_zeros(rows, frames, bins)
        predicted, made = audio.new_zeros(rows, steps, 1), torch.zeros(rows, steps, dtype=torch.long)
        for b in range(rows):
            own, length = int((text[b] != 0).sum()), int(audio_lengths[b])
            x, log_durations = self.characters(text[b, :own], speaker[b])
            means = self["Means head"](x)
            durations, _ = aligner_reference(means, audio[b : b + 1, :length], torch.tensor([own]),
                                             torch.tensor([length]))
            mel[b, :length] = self.mel(x, durations[0])
            prior[b, :length] = torch.repeat_interleave(means[0], durations[0], dim=0)
            predicted[b, :own, 0], made[b, :own] = log_durations, durations[0]
        return mel, prior, predicted, made


def voice_reference(spec: dict[str, Any], model: torch.nn.Module, batch: dict[str, torch.Tensor],
                    arguments: list[str]) -> dict[str, Any]:
    """The export against VoiceReference on the first batch from the same
    weights, both in float64: the durations exactly, every output on the
    recordings' own characters and frames (the export's values past them are
    read by nothing) and every parameter's gradient. Raises past
    SPEECH_PARTS_TOLERANCE."""
    node_of = {m["module"]: m["node"] for m in spec["modules"]}
    exported = copy.deepcopy(model).double().train()
    weights = {}
    for name, value in exported.state_dict().items():
        module, rest = name.split(".", 1)
        weights[node_of[module] + "." + rest] = value
    reference = VoiceReference(weights["Text embedding.weight"].shape[0]).double().train()
    reference.load_state_dict(weights)
    given = {a: batch[a].double() if batch[a].is_floating_point() else batch[a] for a in arguments}
    *outputs, made = exported(*(given[a] for a in arguments))
    *expected, expected_made = reference(**given)
    if not torch.equal(made, expected_made):
        raise ValueError(f"{spec['model']}: the export's aligned durations differ from the float64 search")
    frames = torch.arange(given["audio"].shape[1])[None, :] < batch["audio_lengths"][:, None]
    real = [frames[..., None], frames[..., None], (batch["text"] != 0)[..., None]]
    generator = torch.Generator().manual_seed(SEED + 2)
    upstream = [torch.randn(e.shape, generator=generator, dtype=torch.float64) * r for e, r in zip(expected, real)]
    torch.autograd.backward(outputs, upstream)
    torch.autograd.backward(expected, upstream)
    gradients = {n: p.grad for n, p in reference.named_parameters()}
    output_diff = max(float(((o - e) * r).detach().abs().max()) for o, e, r in zip(outputs, expected, real))
    gradient_diff = 0.0
    for name, p in exported.named_parameters():
        module, rest = name.split(".", 1)
        gradient_diff = max(gradient_diff, float((p.grad - gradients[node_of[module] + "." + rest]).abs().max()))
    if not max(output_diff, gradient_diff) <= SPEECH_PARTS_TOLERANCE:
        raise ValueError(f"{spec['model']}: the export differs from torch's own model: outputs {output_diff}, "
                         f"gradients {gradient_diff}")
    return {"tolerance": SPEECH_PARTS_TOLERANCE, "outputs": [plain(e) for e in expected],
            "upstream": [plain(u) for u in upstream], "output_max_abs": output_diff, "gradient_max_abs": gradient_diff}


SPEECH_PARTS_MODULES = {"Text embedding": "text", "Text encoder": "encoder", "Duration head": "head",
                        "Frame encoder": "frame_encoder", "Frames head": "frames", "Means head": "means",
                        "Pitch head": "pitch_head", "Pitch conv": "pitch_conv"}


def speech_parts_reference(spec: dict[str, Any], model: torch.nn.Module, batch: dict[str, torch.Tensor],
                           arguments: list[str]) -> dict[str, Any]:
    """The export against the model written here from torch's own modules,
    on the first batch from the same weights: every output (the aligner's
    durations exactly, a pitch average as an output without a gradient) and
    every parameter's gradient for fixed upstream gradients. Raises past
    SPEECH_PARTS_TOLERANCE."""
    if "speakers" in spec["speech_parts"]:
        return voice_reference(spec, model, batch, arguments)
    to_reference = {m["module"]: SPEECH_PARTS_MODULES[m["node"]] for m in spec["modules"]
                    if m["node"] in SPEECH_PARTS_MODULES}
    renamed = {}
    for name, value in model.state_dict().items():
        module, rest = name.split(".", 1)
        renamed[to_reference[module] + "." + rest] = value
    width, bins = renamed["text.weight"].shape[1], spec["speech_parts"]["audio"]["bins"]
    if spec["speech_parts"].get("aligner"):
        reference_type = PitchReference if "pitch" in spec["speech_parts"] else AlignerReference
        reference = reference_type(renamed["text.weight"].shape[0], width, bins)
    else:
        reference = RegulatorReference(renamed["text.weight"].shape[0], width, 2,
                                       renamed["encoder.linear1.weight"].shape[0], bins)
    reference.load_state_dict(renamed)
    model.train()
    reference.train()
    outputs = model(*(batch[a] for a in arguments))
    expected = reference(*(batch[a] for a in arguments))
    made = [o for o in outputs if not o.requires_grad]
    outputs = [o for o in outputs if o.requires_grad]
    expected_made = [e for e in expected if not e.requires_grad]
    expected = [e for e in expected if e.requires_grad]
    if len(made) != len(expected_made) or len(outputs) != len(expected):
        raise ValueError(f"{spec['model']}: the export returns {len(outputs)} predictions and {len(made)} made "
                         f"targets, torch's own model {len(expected)} and {len(expected_made)}")
    # The reference returns the frames, the prior, the duration head (then the
    # pitch head): the export returns its predictions in the losses' order (the
    # frames loss, the prior loss, the duration loss, the pitch loss), the same;
    # then what the model made, the aligner's durations (then the average).
    for m, e in zip(made, expected_made):
        if m.shape != e.shape or not (torch.equal(m, e) if not e.is_floating_point() else
                                      float((m - e).abs().max()) <= SPEECH_PARTS_TOLERANCE):
            raise ValueError(f"{spec['model']}: a target the export makes differs from torch's own model's (the "
                             "float64 search's durations, or each character's mean pitch)")
    generator = torch.Generator().manual_seed(SEED + 2)
    upstream = [torch.randn(e.shape, generator=generator) for e in expected]
    model.zero_grad()
    reference.zero_grad()
    torch.autograd.backward(outputs, upstream)
    torch.autograd.backward(expected, upstream)
    gradients = dict(reference.named_parameters())
    output_diff = max(float((o - e).abs().max()) for o, e in zip(outputs, expected))
    gradient_diff = 0.0
    for name, p in model.named_parameters():
        module, rest = name.split(".", 1)
        theirs = gradients[to_reference[module] + "." + rest].grad
        mine = p.grad if p.grad is not None else torch.zeros_like(p)
        gradient_diff = max(gradient_diff, float((mine - (theirs if theirs is not None else 0.0)).abs().max()))
    model.zero_grad()
    if max(output_diff, gradient_diff) > SPEECH_PARTS_TOLERANCE:
        raise ValueError(f"{spec['model']}: the export differs from torch's own model: outputs {output_diff}, "
                         f"gradients {gradient_diff}")
    return {"tolerance": SPEECH_PARTS_TOLERANCE, "outputs": [plain(e) for e in expected],
            "upstream": [plain(u) for u in upstream], "output_max_abs": output_diff, "gradient_max_abs": gradient_diff}


class PairsReference(torch.nn.Module):
    """The two encoders of torch's own modules, each row on its own, cut to its
    own characters or frames: the last step of a GRU, then a Linear."""

    def __init__(self, weights: dict[str, torch.Tensor]):
        super().__init__()
        ids, width = weights["embedding.weight"].shape
        out, hidden = weights["text_row.weight"].shape
        self.embedding = torch.nn.Embedding(ids, width)
        self.text_gru = torch.nn.GRU(width, hidden, batch_first=True)
        self.text_row = torch.nn.Linear(hidden, out)
        self.audio_gru = torch.nn.GRU(weights["audio_gru.weight_ih_l0"].shape[1], hidden, batch_first=True)
        self.audio_row = torch.nn.Linear(hidden, out)
        self.double().load_state_dict(weights)

    def forward(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        texts = [self.embedding(row[row != 0][None]) for row in batch["text"]]
        audios = [row[None, : int(own)].double() for row, own in zip(batch["audio"], batch["audio_lengths"])]
        return (torch.cat([self.text_row(self.text_gru(row)[0][:, -1]) for row in texts]),
                torch.cat([self.audio_row(self.audio_gru(row)[0][:, -1]) for row in audios]))


PAIRS_MODULES = {"Text embedding": "embedding", "Text GRU": "text_gru", "Text row": "text_row", "Audio GRU": "audio_gru",
                 "Audio row": "audio_row", "Pairs": "pairs"}


def pairs_reference(spec: dict[str, Any], model: torch.nn.Module, batch: dict[str, torch.Tensor],
                    step_one: dict[str, Any]) -> dict[str, Any]:
    """The export's first step against the float64 reference from the same
    weights: the output, the loss and every gradient. Raises past the spec's
    step_one tolerances (a scale near 100 makes large gradients, so each is held
    relative to its parameter's largest)."""
    form, tolerance = spec["speech_parts"]["pairs"]["form"], spec["step_one"]
    to_reference = {m["module"]: PAIRS_MODULES[m["node"]] for m in spec["modules"]}
    renamed = lambda name: to_reference[name.split(".", 1)[0]] + "." + name.split(".", 1)[1]
    weights = {renamed(n): p.detach().double() for n, p in model.named_parameters()}
    learned = {n.split(".")[1]: p.clone().requires_grad_() for n, p in weights.items() if n.startswith("pairs.")}
    encoders = PairsReference({n: p for n, p in weights.items() if not n.startswith("pairs.")})
    a, b = encoders(batch)
    leaves = {"a": a, "b": b, **learned}
    items = {}
    numbers = [items.setdefault(tuple(row.tolist()), len(items)) for row in batch["text"]]
    loss = loss_of_rows(scores_of(leaves), numbers, form).mean()
    loss.backward()
    output, = step_one["outputs"]
    output_apart = float((torch.tensor(output["values"], dtype=torch.float64).view(output["shape"]) -
                          paired(leaves).detach()).abs().max())
    loss_apart = abs(step_one["loss"] - float(loss.detach()))
    gradients = {**{n: p.grad for n, p in encoders.named_parameters()}, **{"pairs." + n: p.grad for n, p in learned.items()}}
    gradient_apart = 0.0
    for name, g in step_one["gradients"].items():
        want = gradients[renamed(name)]
        apart = (torch.tensor(g["values"], dtype=torch.float64).view(g["shape"]) - want).abs().max() / want.abs().max()
        gradient_apart = max(gradient_apart, float(apart))
    if max(output_apart, loss_apart) > tolerance["tolerance"] or gradient_apart > tolerance["gradient_tolerance"]:
        raise ValueError(f"{spec['model']}: the export differs from torch's own model: output {output_apart:.3g}, "
                         f"loss {loss_apart:.3g}, gradients {gradient_apart:.3g} of their largest")
    return {**tolerance, "output_max_abs": output_apart, "loss_max_abs": loss_apart, "gradient_max_relative": gradient_apart}


class SpeechPartsLoader:
    """The loop's train_loader: each batch as the loop unpacks it, by name.
    Before each next batch (and at the end) it records the step just done:
    the running loss (each loss's epoch mean over its own real elements
    times its weight, summed), every parameter and buffer and, with an
    aligner, the durations it made and their smallest decision margin."""

    def __init__(self, data, names, batch_size, steps, namespace, weights, calls, aligner):
        self.data, self.names, self.batch_size, self.steps = data, names, batch_size, steps
        self.namespace, self.weights, self.calls, self.aligner = namespace, weights, calls, aligner
        self.records: list[dict[str, Any]] = []
        self.losses: list[float] = []
        self.totals = [0.0] * len(weights)
        self.counts = [0.0] * len(weights)
        self.grad_max: dict[str, torch.Tensor] = {}

    def record(self):
        if len(self.calls) != len(self.weights):
            raise ValueError(f"the loop's step computed {len(self.calls)} losses, not {len(self.weights)}")
        for i, (value, count) in enumerate(self.calls):
            self.totals[i] += value * count
            self.counts[i] += count
        running = sum(w * t / c for w, t, c in zip(self.weights, self.totals, self.counts))
        batch_losses = [value for value, _ in self.calls]
        self.calls.clear()
        self.losses.append(float(self.namespace["loss"].detach()))
        for name, p in self.namespace["model"].named_parameters():
            g = p.grad.detach().abs() if p.grad is not None else torch.zeros_like(p)
            self.grad_max[name] = torch.maximum(self.grad_max[name], g) if name in self.grad_max else g
        record = {"step": len(self.records) + 1, "batch_loss": self.losses[-1], "batch_losses": batch_losses,
                  "running_loss": running, "parameters": state(self.namespace["model"])}
        if self.aligner is not None:
            record.update(self.aligner.take())
        self.records.append(record)

    def batch(self, b: int) -> dict[str, torch.Tensor]:
        return speech_batch(self.data, b * self.batch_size, self.batch_size)

    def __iter__(self):
        for b in range(self.steps):
            if b > 0:
                self.record()
            batch = self.batch(b)
            yield tuple(batch[n] for n in self.names)
        self.record()


class AlignerWatch:
    """A forward hook on the export's Monotonic Alignment: each call's
    durations and, by the float64 search on its Means and Frames, the
    smallest decision margin (they must agree: a margin that small would let
    rounding pick another path)."""

    def __init__(self, module: torch.nn.Module):
        self.durations: torch.Tensor | None = None
        self.margin = float("inf")
        module.register_forward_hook(self.hook)

    def hook(self, module, inputs, output):
        means, frames, text_lengths, audio_lengths = inputs
        written, margin = aligner_reference(means, frames, text_lengths, audio_lengths)
        if not torch.equal(written, output.cpu()):
            raise ValueError("the export's aligned durations differ from the float64 search")
        self.durations, self.margin = output.detach().clone(), margin

    def take(self) -> dict[str, Any]:
        return {"aligned_durations": plain(self.durations), "decision_margin": self.margin}


def watch_loop(namespace: dict[str, Any]) -> tuple[list[tuple[float, float]], AlignerWatch | None]:
    """Each masked loss the loop computes, with its real rows' count, and what
    the aligner makes."""
    if "masked_loss" not in namespace:
        return watch_criteria(namespace), None
    calls: list[tuple[float, float]] = []
    masked_loss = namespace["masked_loss"]

    def recording_masked_loss(criterion, output, target, lengths, reduction="mean"):
        value = masked_loss(criterion, output, target, lengths, reduction)
        calls.append((float(value.detach()), float(lengths.sum())))
        return value

    namespace["masked_loss"] = recording_masked_loss
    aligner_type = namespace.get("MonotonicAlignment")
    modules = [m for m in namespace["model"].modules() if aligner_type is not None and isinstance(m, aligner_type)]
    return calls, AlignerWatch(modules[0]) if modules else None


def watch_criteria(namespace: dict[str, Any]) -> list[tuple[float, float]]:
    """Each loss the loop computes, in its order, with the rows it is the mean of."""
    calls: list[tuple[float, float]] = []
    for name in sorted(n for n in namespace if n == "criterion" or n.startswith("criterion_")):
        namespace[name].register_forward_hook(
            lambda module, inputs, output: calls.append((float(output.detach()), float(inputs[0].shape[0]))))
    return calls


def hold_speech_rows(name: str, spec: dict[str, Any], setup: str, loop: str, model: torch.nn.Module,
                     names: list[str], arguments: list[str]) -> tuple[int, float]:
    """hold_rows for a speech-parts model: the data_seed of the first rows, no
    decision of whose alignments is within the score bound of a tie, or on which
    a scale that is to reach 100 is held there."""
    size, bound = spec["batch_size"], spec["speech_parts"].get("score_bound")
    held_steps = spec["speech_parts"].get("pairs", {}).get("steps_at_100", 0)
    start = {n: v.clone() for n, v in model.state_dict().items()}

    def attempt(seed: int):
        data = make_speech_parts({**spec, "speech_parts": {**spec["speech_parts"], "data_seed": seed}})
        first = speech_batch(data, 0, size)

        def run(moved: dict[str, torch.Tensor]) -> list[dict[str, Any]]:
            namespace = fresh_export(setup, name, [first[a] for a in arguments], moved)
            calls, watch = watch_loop(namespace)
            loader = SpeechPartsLoader(data, names, size, spec["steps"], namespace,
                                       [l["weight"] for l in spec["losses"]], calls, watch)
            namespace.update({"train_loader": loader, "num_epochs": 1})
            exec(compile(loop, f"{name}.py (example loop)", "exec"), namespace)
            return loader.records

        records = run(start)
        if bound is not None and min(r["decision_margin"] for r in records) <= bound:
            return None, math.inf
        if held_steps and steps_at_100(records) < held_steps:
            return None, math.inf
        return None, nudged_apart(lambda moved: recorded(run(moved)), start, recorded(records), spec["tolerance"])

    seed, _, apart = first_seed_that_holds(spec["speech_parts"]["data_seed"], attempt, tries=200)
    return seed, apart


def steps_at_100(records: list[dict[str, Any]]) -> int:
    """The steps after which the learned scale is at its limit."""
    most = float(torch.tensor(MOST_LOG_SCALE, dtype=torch.float32))
    return sum(values["values"] == [most] for r in records for n, values in r["parameters"].items() if n.endswith(".log_scale"))


def run_speech_parts(name: str, spec: dict[str, Any], code: str, setup: str, loop: str,
                     namespace: dict[str, Any]) -> dict[str, Any]:
    """A model whose layers make lengths or targets: the export against
    torch's own model, the first step (the loop's own lines up to the
    backward), then the loop over the spec's steps."""
    model = namespace["model"]
    steps, size = spec["steps"], spec["batch_size"]
    data = make_speech_parts(spec)
    names, returned, body = loop_names(loop)
    arguments = re.search(r"= model\((.*)\)", loop).group(1).split(", ")
    first = speech_batch(data, 0, size)
    model.eval()
    with torch.no_grad():
        model(*(first[a] for a in arguments))  # materialises the lazy layers
    model.train()
    init_name = f"{name}_init.pth"
    torch.save({k: v.detach().clone() for k, v in model.state_dict().items()}, MODELS_DIR / init_name)
    apart = None
    if spec["speech_parts"].get("held_rows"):
        spec["speech_parts"]["data_seed"], apart = hold_speech_rows(name, spec, setup, loop, model, names, arguments)
        data = make_speech_parts(spec)
        first = speech_batch(data, 0, size)
    pairs = spec["speech_parts"].get("pairs")
    reference = None if pairs else speech_parts_reference(spec, model, first, arguments)
    calls, watch = watch_loop(namespace)

    # The first step: the loop's own lines from the starting weights, up to
    # the backward (before clipping and the optimizer).
    upto = next(i for i, line in enumerate(body) if line.strip() == "loss.backward()")
    scope = dict(namespace)
    scope.update({n: first[n] for n in names})
    exec(compile("\n".join(body[: upto + 1]) + "\n", f"{name}.py (first step)", "exec"), scope)
    step_one = {"outputs": [plain(scope[n]) for n in returned if scope[n].is_floating_point() and
                            scope[n].requires_grad],
                "losses": [value for value, _ in calls], "loss": float(scope["loss"].detach()),
                "gradients": {n: plain(p.grad) for n, p in model.named_parameters()}}
    if watch is not None:
        step_one.update(watch.take())
    if pairs:
        reference = pairs_reference(spec, model, first, step_one)
    calls.clear()
    model.zero_grad()

    loader = SpeechPartsLoader(data, names, size, steps, namespace, [l["weight"] for l in spec["losses"]], calls,
                               watch)
    namespace.update({"train_loader": loader, "num_epochs": 1})
    exec(compile(loop, f"{name}.py (example loop)", "exec"), namespace)
    noise_mask = noise_mask_of(loader)
    margins = [r["decision_margin"] for r in loader.records if "decision_margin" in r]
    if watch is not None:
        bound = spec["speech_parts"]["score_bound"]
        closest = min(margins + [step_one["decision_margin"]])
        if closest <= bound:
            raise ValueError(f"{name}: a decision of the alignment search is {closest} from a tie, within the score "
                             f"bound {bound}: pick another data_seed")
    print(f"{name}: {len(loader.records)} steps, loss {loader.losses[0]:.6f} -> {loader.losses[-1]:.6f}, "
          f"against torch's own model: outputs {reference['output_max_abs']:.2e}, gradients "
          + (f"{reference['gradient_max_relative']:.2e} of their largest, loss {reference['loss_max_abs']:.2e}, "
             f"{steps_at_100(loader.records)} steps at scale 100" if pairs else f"{reference['gradient_max_abs']:.2e}")
          + (f", smallest decision margin {min(margins):.3e}" if margins else "")
          + f", noise-driven {sorted(noise_mask)}")
    rows = min(steps * size, spec["rows"])
    parts = {"text": plain(data["text"][:rows]), "audio": plain(data["audio"][:rows])}
    if "durations" in names:
        parts["durations"] = plain(data["durations"][:rows])
    for part in ("speaker", "pitch", "voiced"):
        if part in names:
            parts[part] = plain(data[part][:rows])
    return {
        "name": name,
        "summary": spec["summary"],
        "export_sha256": hashlib.sha256(code.encode("utf-8")).hexdigest(),
        "task": spec["task"],
        "rows": rows,
        "batch_size": size,
        "init_weights": init_name,
        "speech_parts": parts,
        "part_lengths": {"text": data["text_lengths"][:rows].tolist(), "audio": data["audio_lengths"][:rows].tolist()},
        "losses": spec["losses"],
        "tolerance": spec["tolerance"],
        **({"score_bound": spec["speech_parts"]["score_bound"]} if watch is not None else {}),
        **({"nudged": nudge_record(apart)} if apart is not None else {}),
        "reference": reference,
        "step_one": step_one,
        "steps": loader.records,
        "noise_mask": noise_mask,
    }


# A model that takes noise out of recordings (the spec's "sound_parts",
# TOFIX251 251.21d): the noisy sound's log spectrum gives a mask, the mask on
# the noisy sound's spectrum gives sound back, and two losses compare it with
# the clean recording. The loader hands out each batch as the Engine's audio
# batcher pads it: to its own longest recording, each with its own samples and
# frames, the same few recordings again and again.


def make_sounds(spec: dict[str, Any], seed: int) -> dict[str, list[torch.Tensor]]:
    """Per recording, on its own samples: the clean sound (two tones that
    swell), the noisy one (noise at the spec's level under it) and its features
    (the log of its power spectrum, each frequency scaled over all of them)."""
    parts, generator = spec["sound_parts"], torch.Generator().manual_seed(seed)
    drawn = lambda lo, hi: lo + (hi - lo) * float(torch.rand((), generator=generator))
    window = torch.hann_window(parts["n_fft"])
    clean, noisy, features = [], [], []
    for row in range(parts["recordings"]):
        samples = parts["shortest"] if row == 0 else int(torch.randint(parts["shortest"], parts["samples"] + 1, (),
                                                                       generator=generator))
        t = torch.arange(samples)
        sound = (0.4 * torch.sin(2 * math.pi * drawn(0.02, 0.09) * t) +
                 0.2 * torch.sin(2 * math.pi * drawn(0.15, 0.3) * t)) * (0.6 + 0.4 * torch.sin(t / drawn(20.0, 60.0)))
        noise = torch.randn(samples, generator=generator)
        noise *= sound.square().mean().sqrt() / noise.square().mean().sqrt() * 10.0 ** (-parts["snr_db"] / 20.0)
        clean.append(sound)
        noisy.append(sound + noise)
        spectrum = torch.stft(noisy[-1], parts["n_fft"], parts["hop"], window=window, return_complex=True)
        features.append((spectrum.abs().square() + 1e-10).log().transpose(0, 1))
    every = torch.cat(features)
    return {"audio": [(f - every.mean(0)) / every.std(0) for f in features], "sound": [n[:, None] for n in noisy],
            "clean": [c[:, None] for c in clean]}


def sound_batch(data: dict[str, list[torch.Tensor]], b: int, size: int) -> dict[str, torch.Tensor]:
    """Batch `b` by the names the export's loop unpacks, each part padded with
    0 to its longest recording; past the last recording, the first ones again."""
    batch = {}
    for part, rows in data.items():
        own = [rows[(b * size + r) % len(rows)] for r in range(size)]
        batch[part] = torch.nn.utils.rnn.pad_sequence(own, batch_first=True)
        batch[part + "_lengths"] = torch.tensor([row.shape[0] for row in own])
    return batch


class NoiseRemovalReference(torch.nn.Module):
    """torch's own modules on one recording at a time, cut to its own frames
    and samples; the losses as generate_sound_loss_fixtures.py writes them."""

    def __init__(self, bins: int, width: int, n_fft: int, hop: int):
        super().__init__()
        self.gru = torch.nn.GRU(bins, width, batch_first=True)
        self.head = torch.nn.Linear(width, bins)
        self.n_fft, self.hop = n_fft, hop

    def forward(self, batch: dict[str, torch.Tensor]) -> list[torch.Tensor]:
        cleaned = []
        for b in range(batch["sound"].shape[0]):
            own = int(batch["sound_lengths"][b])
            sound = batch["sound"][b, :own, 0]
            frames = batch["audio"][b : b + 1, : int(batch["audio_lengths"][b])]
            window = torch.hann_window(self.n_fft, dtype=sound.dtype)
            spectrum = torch.stft(sound, self.n_fft, self.hop, window=window, return_complex=True)
            mask = torch.sigmoid(self.head(self.gru(frames)[0]))[0].transpose(0, 1)
            cleaned.append(torch.istft(spectrum * mask, self.n_fft, self.hop, window=window, length=own))
        return cleaned


def sound_reference(spec: dict[str, Any], model: torch.nn.Module, batch: dict[str, torch.Tensor],
                    step_one: dict[str, Any]) -> dict[str, Any]:
    """The export's first step (its cleaned sounds, each loss, every gradient of
    their weighted sum) against the float64 reference from the same weights.
    Raises past the spec's step_one tolerances: a loss in dB has large
    gradients, so each is held relative to its parameter's largest."""
    parts, tolerance = spec["sound_parts"], spec["step_one"]
    weights = {n: p.detach().double() for n, p in model.named_parameters()}
    to_reference = {m["module"]: {"GRU": "gru", "Bins": "head"}.get(m["node"]) for m in spec["modules"]}
    renamed = {to_reference[n.split(".", 1)[0]] + "." + n.split(".", 1)[1]: v for n, v in weights.items()}
    reference = NoiseRemovalReference(parts["n_fft"] // 2 + 1, renamed["gru.weight_hh_l0"].shape[1], parts["n_fft"],
                                      parts["hop"]).double()
    reference.load_state_dict(renamed, strict=True)
    wide = {n: v.double() if v.is_floating_point() else v for n, v in batch.items()}
    cleaned = reference(wide)
    clean = [wide["clean"][b, : c.shape[0], 0] for b, c in enumerate(cleaned)]
    rate = parts["sample_rate"]
    resolutions = [(2 ** math.ceil(math.log2(w * rate // 1000)), w * rate // 1000, h * rate // 1000)
                   for w, h in parts["windows_ms"]]
    losses = [torch.stack([si_sdr(e, s) for e, s in zip(cleaned, clean)]).mean(),
              torch.stack([stft_loss(e, s, resolutions) for e, s in zip(cleaned, clean)]).mean()]
    loss = sum(l["weight"] * value for l, value in zip(spec["losses"], losses))
    loss.backward()
    padded = torch.nn.utils.rnn.pad_sequence(cleaned, batch_first=True)[..., None].detach()
    values = lambda t: torch.tensor(t["values"], dtype=torch.float64).view(t["shape"])
    output_apart = max(float((values(o) - padded).abs().max()) for o in step_one["outputs"])
    loss_apart = max(abs(a - float(b.detach())) for a, b in zip(step_one["losses"] + [step_one["loss"]], losses + [loss]))
    gradients = dict(reference.named_parameters())
    gradient_apart = 0.0
    for name, g in step_one["gradients"].items():
        module, rest = name.split(".", 1)
        want = gradients[to_reference[module] + "." + rest].grad
        gradient_apart = max(gradient_apart, float((values(g) - want).abs().max() / want.abs().max()))
    if max(output_apart, loss_apart) > tolerance["tolerance"] or gradient_apart > tolerance["gradient_tolerance"]:
        raise ValueError(f"{spec['model']}: the export differs from torch's own model: outputs {output_apart:.3g}, "
                         f"losses {loss_apart:.3g}, gradients {gradient_apart:.3g} of their largest")
    return {**tolerance, "output_max_abs": output_apart, "loss_max_abs": loss_apart, "gradient_max_relative": gradient_apart}


class SoundLoader(SpeechPartsLoader):
    """SpeechPartsLoader's records on sound_batch's batches."""

    def batch(self, b: int) -> dict[str, torch.Tensor]:
        return sound_batch(self.data, b, self.batch_size)


def run_sound_parts(name: str, spec: dict[str, Any], code: str, setup: str, loop: str,
                    namespace: dict[str, Any]) -> dict[str, Any]:
    """A model that gives sound: its first step held against torch's own
    model, then the loop over the spec's steps, on the first recordings by
    their seed whose run holds from a nudged start."""
    model, steps, size = namespace["model"], spec["steps"], spec["batch_size"]
    names, returned, body = loop_names(loop)
    arguments = re.search(r"= model\((.*)\)", loop).group(1).split(", ")
    weights = [l["weight"] for l in spec["losses"]]
    first = sound_batch(make_sounds(spec, 0), 0, size)
    model.eval()
    with torch.no_grad():
        model(*(first[a] for a in arguments))  # materialises the lazy layers
    model.train()
    start = {k: v.detach().clone() for k, v in model.state_dict().items()}

    def run(data: dict[str, list[torch.Tensor]], moved: dict[str, torch.Tensor]) -> SoundLoader:
        space = fresh_export(setup, name, [sound_batch(data, 0, size)[a] for a in arguments], moved)
        loader = SoundLoader(data, names, size, steps, space, weights, watch_criteria(space), None)
        space.update({"train_loader": loader, "num_epochs": 1})
        exec(compile(loop, f"{name}.py (example loop)", "exec"), space)
        return loader

    def attempt(seed: int):
        data = make_sounds(spec, seed)
        loader = run(data, start)
        return (data, loader), nudged_apart(lambda moved: recorded(run(data, moved).records), start,
                                            recorded(loader.records), spec["tolerance"])

    _, (data, loader), apart = first_seed_that_holds(0, attempt)
    init_name = f"{name}_init.pth"
    torch.save(start, MODELS_DIR / init_name)

    # The first step: the loop's own lines from the starting weights, up to the backward.
    first = sound_batch(data, 0, size)
    calls = watch_criteria(namespace)
    upto = next(i for i, line in enumerate(body) if line.strip() == "loss.backward()")
    scope = {**namespace, **{n: first[n] for n in names}}
    exec(compile("\n".join(body[: upto + 1]) + "\n", f"{name}.py (first step)", "exec"), scope)
    step_one = {"outputs": [plain(scope[n]) for n in returned], "losses": [value for value, _ in calls],
                "loss": float(scope["loss"].detach()),
                "gradients": {n: plain(p.grad) for n, p in model.named_parameters()}}
    reference = sound_reference(spec, model, first, step_one)
    noise_mask = noise_mask_of(loader)
    print(f"{name}: {len(loader.records)} steps, loss {loader.losses[0]:.6f} -> {loader.losses[-1]:.6f}, against "
          f"torch's own model: outputs {reference['output_max_abs']:.2e}, losses {reference['loss_max_abs']:.2e}, "
          f"gradients {reference['gradient_max_relative']:.2e} of their largest, noise-driven {sorted(noise_mask)}")
    return {
        "name": name,
        "summary": spec["summary"],
        "export_sha256": hashlib.sha256(code.encode("utf-8")).hexdigest(),
        "task": spec["task"],
        "rows": steps * size,
        "batch_size": size,
        "init_weights": init_name,
        "sound_parts": {part: plain(torch.cat(rows)) for part, rows in data.items()},
        "part_lengths": {part: [row.shape[0] for row in rows] for part, rows in data.items()},
        "losses": spec["losses"],
        "tolerance": spec["tolerance"],
        "nudged": nudge_record(apart),
        "reference": reference,
        "step_one": step_one,
        "steps": loader.records,
        "noise_mask": noise_mask,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    parser.add_argument("--only", nargs="+", metavar="MODEL", help="train these, and keep the others as --output has them")
    args = parser.parse_args()
    names = sorted(p.stem for p in MODELS_DIR.glob("*.json"))
    if not names:
        raise SystemExit(f"no exports in {MODELS_DIR}: run test_oracle_train --write-exports there first")
    kept = {m["name"]: m for m in json.loads(args.output.read_text(encoding="utf-8"))["models"]} if args.only else {}
    fixture = {
        "schema_version": SCHEMA_VERSION,
        "torch_version": torch.__version__,
        "seed": SEED,
        "tolerance": TOLERANCE,
        "models": [kept[name] if args.only and name not in args.only else run_model(name, args.steps) for name in names],
    }
    args.output.write_text(json.dumps(fixture, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
