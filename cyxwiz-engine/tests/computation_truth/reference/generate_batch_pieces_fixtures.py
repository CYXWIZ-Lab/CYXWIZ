"""Truth for a step whose batch is cut into pieces (ModelStage with StagePiece): PyTorch's own
gradient accumulation.

Model: Linear 6 -> 5, ReLU, Linear 5 -> 3, from fixed float32 weights (torch's own start, seed 166).
Batches of 8 rows in pieces of 2, trained in turn, three steps:
  - step 1: 8 rows; under `ignored` labels of -100 are spread over it and the second piece has nothing else;
  - step 2: 7 rows, so that its last piece has 1;
  - step 3: 8 rows.
Each piece: cross entropy (mean) times n_p / N, then backward, where n_p is what the piece's mean divides
by (its counted rows, or the class weights of their labels together) and N is the batch's; a piece that
counts nothing is skipped (torch's mean of it is NaN). Under reduction `sum` the piece's loss is taken as it
is. Then one optimizer step: SGD lr 0.1 with weight decay 0.01, or Adam lr 0.01.
Recorded per step: the loss (the sum of the pieces' terms), what the batch counts and every parameter after
the step.

Run (torch, CPU): python generate_batch_pieces_fixtures.py
"""
import json
from pathlib import Path

import torch
from torch.nn import functional as F

ROWS_A_PIECE = 2
IGNORED = -100


def model():
    torch.manual_seed(166)
    return torch.nn.Sequential(torch.nn.Linear(6, 5), torch.nn.ReLU(), torch.nn.Linear(5, 3))


def values(named):
    return {("layer0." if name.startswith("0.") else "layer2.") + name.split(".")[1]: t.detach().flatten().tolist()
            for name, t in named}


def train(batches, weights, reduction, optimizer):
    net = model()
    if optimizer == "SGD":
        opt = torch.optim.SGD(net.parameters(), lr=0.1, weight_decay=0.01)
    else:
        opt = torch.optim.Adam(net.parameters(), lr=0.01)
    class_weights = torch.tensor(weights) if weights else None
    steps = []
    for x, y in batches:
        counted = [float(y_p[y_p != IGNORED].numel()) if class_weights is None
                   else class_weights[y_p[y_p != IGNORED]].sum().item() for y_p in y.split(ROWS_A_PIECE)]
        opt.zero_grad()
        loss = 0.0
        for x_p, y_p, n_p in zip(x.split(ROWS_A_PIECE), y.split(ROWS_A_PIECE), counted):
            if n_p == 0:
                continue
            term = F.cross_entropy(net(x_p), y_p, weight=class_weights, ignore_index=IGNORED, reduction=reduction)
            if reduction == "mean":
                term = term * (n_p / sum(counted))
            term.backward()
            loss += term.item()
        opt.step()
        steps.append({"loss": loss, "counted": sum(counted), "parameters": values(net.named_parameters())})
    return steps


def main():
    torch.set_num_threads(1)
    generator = torch.Generator().manual_seed(2027)
    x = torch.randn(23, 6, generator=generator).mul(1000).round() / 1000
    y = torch.randint(0, 3, (23,), generator=generator)
    ignored = y.clone()
    ignored[[1, 2, 3, 7, 9, 14, 20]] = IGNORED  # rows 2 and 3 are the first step's second piece
    sizes = [8, 7, 8]
    cases = []
    for name, labels, weights, reduction, optimizer in [
        ("mean", y, None, "mean", "SGD"),
        ("class weights", y, [1.0, 4.0, 0.5], "mean", "SGD"),
        ("ignored labels", ignored, None, "mean", "SGD"),
        ("class weights and ignored labels", ignored, [1.0, 4.0, 0.5], "mean", "SGD"),
        ("sum", ignored, None, "sum", "SGD"),
        ("Adam", ignored, [1.0, 4.0, 0.5], "mean", "Adam"),
    ]:
        batches = list(zip(x.split(sizes), labels.split(sizes)))
        cases.append({"name": name, "labels": labels.tolist(), "class_weights": weights, "reduction": reduction,
                      "optimizer": optimizer, "steps": train(batches, weights, reduction, optimizer)})
    result = {"torch": torch.__version__, "batch_sizes": sizes, "features": x.tolist(),
              "start": values(model().named_parameters()), "cases": cases}
    fixtures = Path(__file__).resolve().parents[1] / "fixtures"
    (fixtures / "batch_pieces_pytorch.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8",
                                                       newline="\n")


if __name__ == "__main__":
    main()
