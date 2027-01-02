"""Truth for values that cross a pipeline's cut as 16-bit ones (half_values.h): PyTorch's own float16.

The rounding: a tensor is scaled by the power of two that brings its largest finite value to 2^14..2^15,
turned into float16 and back, and scaled back. `packing` has the 16-bit numbers of chosen values, as bits.

The steps are those of generate_batch_pieces_fixtures.py (Linear 6 -> 5, ReLU, Linear 5 -> 3; batches of 8, 7
and 8 rows in pieces of 2), with the ReLU's output rounded on its way to the second Linear and its gradient on
the way back, each piece by itself. As a stage does it, each piece's loss is a sum and the summed gradients are
divided once by what the batch counts.

A value that lies next to the middle of two 16-bit numbers would round one way here and the other way where a
sum ends in another last bit. So the first seed is taken with which no value is nearer to a middle than 0.5% of
the distance of two 16-bit numbers. `rounding_shows` is how far the parameters end from those of the same steps
without rounding.

Run (torch, CPU): python generate_cut_rounding_fixtures.py
"""
import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F

ROWS_A_PIECE = 2
IGNORED = -100
SIZES = [8, 7, 8]
NEAREST = 0.005


def exponent_of(x):
    sizes = x.abs()[x.isfinite()]
    largest = sizes.max().item() if sizes.numel() else 0.0
    return math.frexp(largest)[1] - 15 if largest else 0


def halves(x, exponent):
    return (x.double() * 2.0 ** -exponent).float().to(torch.float16)


def rounded(x):
    exponent = exponent_of(x)
    return (halves(x, exponent).double() * 2.0 ** exponent).float()


def from_a_middle(x):
    """The least distance of a value to the middle of two 16-bit numbers, in distances of two of them."""
    scaled = (x.abs().double() * 2.0 ** -exponent_of(x)).flatten()
    scaled = scaled[scaled > 0]
    if not scaled.numel():
        return 0.5
    spacing = 2.0 ** (torch.floor(torch.log2(scaled)).clamp(min=-14) - 10)
    return ((scaled / spacing) % 1.0 - 0.5).abs().min().item()


class Cut(torch.autograd.Function):
    """What crosses a cut: rounded both ways, when `rounds`; `nearest` keeps the least distance to a middle."""
    rounds = True
    nearest = 0.5

    @staticmethod
    def cross(x):
        Cut.nearest = min(Cut.nearest, from_a_middle(x))
        return rounded(x) if Cut.rounds else x.clone()

    @staticmethod
    def forward(_, x):
        return Cut.cross(x)

    @staticmethod
    def backward(_, gradient):
        return Cut.cross(gradient)


def model(seed):
    torch.manual_seed(seed)
    return torch.nn.Linear(6, 5), torch.nn.Linear(5, 3)


def parameters(net):
    return {f"layer{layer}.{name}": t.detach().flatten().tolist()
            for layer, part in zip((0, 2), net) for name, t in part.named_parameters()}


def train(seed, batches, weights, optimizer, rounds):
    Cut.rounds = rounds
    net = model(seed)
    both = [*net[0].parameters(), *net[1].parameters()]
    opt = torch.optim.SGD(both, lr=0.1, weight_decay=0.01) if optimizer == "SGD" else torch.optim.Adam(both, lr=0.01)
    class_weights = torch.tensor(weights) if weights else None
    steps = []
    for x, y in batches:
        kept = y[y != IGNORED]
        counted = float(kept.numel()) if class_weights is None else class_weights[kept].sum().item()
        opt.zero_grad()
        total = 0.0
        for x_p, y_p in zip(x.split(ROWS_A_PIECE), y.split(ROWS_A_PIECE)):
            loss = F.cross_entropy(net[1](Cut.apply(F.relu(net[0](x_p)))), y_p, weight=class_weights, ignore_index=IGNORED,
                                   reduction="sum")
            loss.backward()
            total += loss.item()
        for p in both:
            p.grad /= counted
        opt.step()
        steps.append({"loss": total / counted, "counted": counted, "parameters": parameters(net)})
    return steps


def furthest(a, b):
    return max(abs(x - y) for name in a for x, y in zip(a[name], b[name]))


def packing():
    generator = torch.Generator().manual_seed(16)
    wide = torch.rand(64, generator=generator) * 34.0 - 30.0  # exponents of ten from -30 to 4
    signs = torch.randint(0, 2, (64,), generator=generator) * 2.0 - 1.0
    ulp = 2.0 ** -10
    sets = {
        "ordinary": torch.randn(64, generator=generator),
        "a wide range": signs * 10.0 ** wide,
        "middles go to the even one": torch.tensor([1.0, 1 + ulp / 2, 1 + ulp * 3 / 2, 1 + ulp * 5 / 2, -(1 + ulp / 2), 1 + ulp * 0.501, 1.75]),
        "the largest rounds up": torch.tensor([1.99999, -1.0, 0.25]),
        "zeros": torch.tensor([0.0, -0.0, 0.0]),
        "very small": torch.tensor([1e-45, -3e-45, 1e-40, 2e-39, 0.0]),
        "very large": torch.tensor([3e38, -1e38, 1.0, 1e25]),
        "not finite": torch.tensor([math.inf, -math.inf, math.nan, 2.5, -0.001]),
        "nothing finite": torch.tensor([math.inf, math.nan]),
    }
    result = []
    for name, x in sets.items():
        exponent = exponent_of(x)
        bits = [int(v) & 0xFFFF for v in halves(x, exponent).view(torch.int16)]
        back = rounded(x)
        result.append({"name": name, "exponent": exponent, "halves": bits,
                       "floats": [int(v) & 0xFFFFFFFF for v in x.float().view(torch.int32)],
                       "back": [int(v) & 0xFFFFFFFF for v in back.view(torch.int32)]})
    return result


def main():
    torch.set_num_threads(1)
    generator = torch.Generator().manual_seed(2027)
    x = torch.randn(23, 6, generator=generator).mul(1000).round() / 1000
    y = torch.randint(0, 3, (23,), generator=generator)
    ignored = y.clone()
    ignored[[1, 2, 3, 7, 9, 14, 20]] = IGNORED  # rows 2 and 3 are the first step's second piece
    kinds = [("mean", y, None, "SGD"), ("class weights and ignored labels", ignored, [1.0, 4.0, 0.5], "SGD"),
             ("Adam", y, None, "Adam")]
    cases = []
    for name, labels, weights, optimizer in kinds:
        batches = list(zip(x.split(SIZES), labels.split(SIZES)))
        for seed in range(166, 1166):
            Cut.nearest = 0.5
            steps = train(seed, batches, weights, optimizer, True)
            if Cut.nearest >= NEAREST:
                break
        else:
            raise SystemExit(f"{name}: no seed keeps every value from a middle")
        plain = train(seed, batches, weights, optimizer, False)
        cases.append({"name": name, "labels": labels.tolist(), "class_weights": weights, "reduction": "mean",
                      "optimizer": optimizer, "seed": seed, "start": parameters(model(seed)), "steps": steps,
                      "rounding_shows": furthest(steps[-1]["parameters"], plain[-1]["parameters"])})
        print(f"{name}: seed {seed}, rounding shows {cases[-1]['rounding_shows']:.3g}")
    result = {"torch": torch.__version__, "batch_sizes": SIZES, "features": x.tolist(), "packing": packing(), "cases": cases}
    fixtures = Path(__file__).resolve().parents[1] / "fixtures"
    (fixtures / "cut_rounding_pytorch.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
