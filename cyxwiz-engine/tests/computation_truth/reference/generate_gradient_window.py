"""Generate full-window SGD references, independently of the engine's microbatch arithmetic."""
import json
from pathlib import Path

import torch
from torch.nn import functional as F


def main():
    torch.set_num_threads(1)
    fixtures = Path(__file__).resolve().parents[1] / "fixtures"
    initial = torch.load(fixtures / "data_parity/sparse_linear_init.pth", weights_only=True, map_location="cpu")
    x = ((torch.arange(170).reshape(17, 10) * 7 % 19) - 9).float() / 8
    y = torch.tensor([0, 0, -100, 1, -100, -100, -100, -100, -100, 1, 0, 2, 2, 1, 0, 1, 0])
    cases = []
    for reduction, weights in [("mean", None), ("mean", [1.0, 4.0, 0.5]), ("sum", None)]:
        layer = torch.nn.Linear(10, 3)
        layer.load_state_dict({k.removeprefix("layer0."): v for k, v in initial.items()})
        opt = torch.optim.SGD(layer.parameters(), lr=0.03)
        updates = []
        class_weights = torch.tensor(weights) if weights else None
        scores = []
        # Four 3-row batches and a final 3+2. The third batch has zero valid labels.
        for features, labels in zip(x.split(12), y.split(12)):
            opt.zero_grad()
            logits = layer(features)
            scores.append(logits.detach())
            F.cross_entropy(logits, labels, weight=class_weights, ignore_index=-100, reduction=reduction).backward()
            opt.step()
            updates.append({k: p.detach().flatten().tolist() for k, p in layer.named_parameters()})
        # Metrics over all contributing rows, independent of how training split the data.
        predictions = torch.cat(scores)
        loss = F.cross_entropy(predictions, y, weight=class_weights, ignore_index=-100, reduction=reduction)
        accuracy = (predictions.argmax(1) == y)[y != -100].float().mean()
        cases.append(dict(reduction=reduction, weights=weights, updates=updates,
                          loss=loss.item(), accuracy=accuracy.item()))
    result = dict(features=x.tolist(), labels=y.tolist(), cases=cases)
    (fixtures / "gradient_window_pytorch.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
