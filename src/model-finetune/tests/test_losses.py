import math

import pytest
import torch
import torch.nn.functional as F

from app import losses


def _features(n=5, d=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    return (F.normalize(torch.randn(n, d, generator=g), dim=-1),
            F.normalize(torch.randn(n, d, generator=g), dim=-1))


def test_clip_loss_matches_the_definition():
    img, txt = _features()
    scale = torch.tensor(20.0)
    sims = (scale * img @ txt.t()).double()
    n = len(sims)
    i2t = -sum(sims[i, i] - torch.logsumexp(sims[i], 0) for i in range(n)) / n
    t2i = -sum(sims[i, i] - torch.logsumexp(sims[:, i], 0) for i in range(n)) / n
    assert losses.clip_loss(img, txt, scale).item() == pytest.approx(((i2t + t2i) / 2).item(), rel=1e-5)


def test_clip_loss_is_low_for_matched_pairs_and_ln_n_for_no_signal():
    img, _ = _features()
    assert losses.clip_loss(img, img, torch.tensor(100.0)).item() < 1e-3
    same = F.normalize(torch.ones(5, 8), dim=-1)
    assert losses.clip_loss(same, same, torch.tensor(10.0)).item() == pytest.approx(math.log(5), rel=1e-5)


def test_siglip_loss_matches_the_definition():
    img, txt = _features(seed=1)
    scale, bias = torch.tensor(10.0), torch.tensor(-5.0)
    logits = (scale * img @ txt.t() + bias).double()
    n = len(logits)
    total = 0.0
    for i in range(n):
        for j in range(n):
            z = logits[i, j] if i == j else -logits[i, j]
            total += math.log1p(math.exp(-z.item()))
    assert losses.siglip_loss(img, txt, scale, bias).item() == pytest.approx(total / n, rel=1e-5)


def test_losses_are_differentiable():
    img, txt = _features()
    img.requires_grad_(True)
    losses.clip_loss(img, txt, torch.tensor(20.0)).backward()
    assert img.grad is not None and torch.isfinite(img.grad).all()


def test_pick_loss():
    assert losses.pick_loss("auto", has_logit_bias=False) == "clip"
    assert losses.pick_loss("auto", has_logit_bias=True) == "siglip"
    assert losses.pick_loss("clip", has_logit_bias=True) == "clip"
    with pytest.raises(ValueError):
        losses.pick_loss("siglip", has_logit_bias=False)
