"""Run complete PyTorch sources emitted by test_code_export from a trusted local build.

Pass --runtime <build>/bin/Release. Put any required Engine DLLs on PATH.
The exported examples leave the caller in charge of providing a batch.
"""

import argparse
import math
import os
from pathlib import Path
import runpy
import subprocess
import tempfile

import torch
import torch.nn.functional as F

from verify_speaker_code_export import Check, check_margin_edges


def generated(exe, option):
    return subprocess.check_output([exe, option], text=True, stdin=subprocess.DEVNULL, encoding="utf-8")


def reference(key, z, ids):
    # Independent Float64 autograd reference on ordinary scores.
    if key == "speaker":
        cos = z / 20.0
        margin = 0.3
        curve = cos * math.cos(margin) - (1 - cos.square()).clamp_min(1e-7).sqrt() * math.sin(margin)
        line = cos - margin * math.sin(margin)
        right = F.one_hot(ids, z.size(-1)).bool()
        adjusted = torch.where(right, torch.where(cos > -math.cos(margin), curve, line), cos)
        return F.cross_entropy(20.0 * adjusted, ids)
    alpha, gamma = (0.375, 0.5) if key == "focal" else (0.25, 2.0)
    nll = F.cross_entropy(z.flatten(0, -2), ids.flatten(), reduction="none")
    terms = alpha * (-torch.expm1(-nll)).pow(gamma) * nll
    return terms.sum() if key == "focal" else terms.mean()


def test_step(key, src, folder):
    path = folder / (key + ".py")
    path.write_text(src, encoding="utf-8")
    ns = runpy.run_path(str(path), run_name="__main__")
    model, criterion, optimizer = ns["model"], ns["criterion"], ns["optimizer"]
    x = torch.randn({"speaker": (3, 7, 13), "focal": (3, 8), "focal_token": (3, 6, 3)}[key])
    model.train()
    scores = model(x)
    shape = {"speaker": (3, 5), "focal": (3, 3), "focal_token": (3, 6, 4)}[key]
    assert scores.shape == shape
    labels = torch.arange(scores.numel() // scores.size(-1)).reshape(scores.shape[:-1]) % scores.size(-1)
    wanted = reference(key, scores.double(), labels)
    params = tuple(model.parameters())
    expected = torch.autograd.grad(wanted, params, retain_graph=True)
    optimizer.zero_grad()
    loss = criterion(scores, labels.int())
    torch.testing.assert_close(loss.double(), wanted.detach(), atol=2e-6, rtol=2e-5)
    loss.backward()
    for weight, grad in zip(params, expected):
        torch.testing.assert_close(weight.grad, grad, atol=3e-6, rtol=3e-5)
    before = [v.detach().clone() for v in params]
    optimizer.step()
    assert any(not torch.equal(v, p) for v, p in zip(before, params))
    model.eval()
    with torch.no_grad():
        predictions = model(x)
        assert predictions.isfinite().all()
        restored = ns["GeneratedModel"]()
        restored.load_state_dict(model.state_dict())
        restored.eval()
        torch.testing.assert_close(restored(x), predictions)
    print(key, "loss error", abs(loss.item() - wanted.item()), "max parameter gradient error",
          max(float((v.grad - g).abs().max()) for v, g in zip(params, expected)))
    return ns


def test_focal_edges(criterion):
    logits = torch.tensor([[20., 0.], [1000., -1000.], [-3e38, 3e38]], requires_grad=True)
    terms = criterion(0.25, 0.5, "none")(logits, torch.zeros(3, dtype=torch.int64))
    upstream = torch.tensor([2., 1., -1.])
    terms.backward(upstream)
    gap = torch.tensor(20., dtype=torch.float64, requires_grad=True)
    expected = 0.25 * torch.sigmoid(-gap).sqrt() * F.softplus(-gap)
    (2 * expected).backward()
    torch.testing.assert_close(terms, torch.tensor([expected.item(), 0., 1.5e38]), rtol=2e-5, atol=0)
    gradients = torch.tensor([[gap.grad.item(), -gap.grad.item()], [0., 0.], [0.25, -0.25]])
    torch.testing.assert_close(logits.grad, gradients, rtol=2e-5, atol=0)
    z = torch.tensor([0.75, -0.5, 0.25], requires_grad=True)
    label = torch.tensor(2)
    zero_gamma = criterion(0.5, 0.0)(z, label)
    zero_gamma.backward()
    torch.testing.assert_close(zero_gamma, 0.5 * F.cross_entropy(z, label))
    torch.testing.assert_close(z.grad, 0.5 * (z.detach().softmax(0) - F.one_hot(label, 3)))
    z.grad = None
    zero_alpha = criterion(0., 0.5)(z, label)
    zero_alpha.backward()
    assert zero_alpha.item() == 0 and not z.grad.any()
    for bad in [-1, 2**32 + 1]:
        try:
            criterion()(logits[0], torch.tensor(bad))
        except ValueError:
            continue
        raise AssertionError(f"invalid ID {bad} was accepted")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", required=True, type=Path)
    runtime = parser.parse_args().runtime.resolve()
    exe = runtime / ("test_code_export.exe" if os.name == "nt" else "test_code_export")
    torch.manual_seed(82)
    torch.set_num_threads(1)
    focal = generated(exe, "--dump-focal")
    with tempfile.TemporaryDirectory() as folder:
        for key in ("focal", "focal_token"):
            src = focal.split(f"BEGIN {key}\n", 1)[1].split(f"\nEND {key}", 1)[0]
            ns = test_step(key, src, Path(folder))
            test_focal_edges(ns["FocalLoss"])
        speaker = generated(exe, "--dump-speaker-margin").split("BEGIN speaker\n", 1)[1].split("\nEND speaker", 1)[0]
        ns = test_step("speaker", speaker, Path(folder))
        check = Check()
        check_margin_edges(check, ns["AngularMarginLoss"])
        assert not check.failures
    print("PASS generated classification losses, gradients, Adam update and reload")


if __name__ == "__main__":
    main()
