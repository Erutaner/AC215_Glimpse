"""Contrastive losses for image-text batches.

Both take L2-normalised image and text features where row i of each belongs
to the same pair. CLIP models were trained with the softmax loss, SigLIP
models with the sigmoid loss; fine-tuning keeps the loss the model was
trained with.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def clip_loss(image_features: torch.Tensor, text_features: torch.Tensor,
              logit_scale: torch.Tensor) -> torch.Tensor:
    """Symmetric InfoNCE (Radford et al., 2021): each image must pick its own
    caption among the batch, and each caption its own image."""
    logits = logit_scale * image_features @ text_features.t()
    labels = torch.arange(len(logits), device=logits.device)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels))


def siglip_loss(image_features: torch.Tensor, text_features: torch.Tensor,
                logit_scale: torch.Tensor, logit_bias: torch.Tensor) -> torch.Tensor:
    """Pairwise sigmoid loss (Zhai et al., 2023): every image-text pair in the
    batch is an independent yes/no decision; summed over pairs, averaged over
    images."""
    logits = logit_scale * image_features @ text_features.t() + logit_bias
    n = len(logits)
    labels = 2 * torch.eye(n, device=logits.device, dtype=logits.dtype) - 1
    return -F.logsigmoid(labels * logits).sum() / n


def pick_loss(name: str, has_logit_bias: bool) -> str:
    if name == "auto":
        return "siglip" if has_logit_bias else "clip"
    if name == "siglip" and not has_logit_bias:
        raise ValueError("the sigmoid loss needs a model with a logit bias (a SigLIP model)")
    return name
