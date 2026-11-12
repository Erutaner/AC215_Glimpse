"""LoRA adapters as weight parametrizations.

LoRA (Hu et al., 2021) freezes a pretrained weight W and learns a low-rank
update: W' = W + (alpha / r) * B @ A, with A of shape (r, in) and B of shape
(out, r). B starts at zero, so training starts from the pretrained model.

The adapters are attached with `torch.nn.utils.parametrize`: the module keeps
its class and its forward code, and every read of the weight returns W plus
the update. That gives one mechanism for the two attention layouts in the
candidate models:

  * open_clip's own transformer (CLIP towers, SigLIP text tower) uses
    `nn.MultiheadAttention`, whose query, key and value projections are the
    three row blocks of a single `in_proj_weight`.
  * timm's ViT (SigLIP vision tower) uses one `nn.Linear` named `qkv` with the
    same three row blocks.

Merging is exact: `merged_state_dict` returns a state dict with the original
keys, loadable by a plain open_clip model, which is what glimpse-eval and the
embedding service expect. `gain` scales the update at merge time, so one
trained adapter yields a family of models between the pretrained one (0) and
the fully fine-tuned one (1).
"""

from __future__ import annotations

import math
from collections import OrderedDict
from typing import Iterator

import torch
from torch import nn
from torch.nn.utils import parametrize

ATTN_SLICES = ("q", "k", "v")
BLOCK_MARKERS = (".resblocks.", ".blocks.")   # open_clip transformer, timm ViT
MLP_LEAVES = {"c_fc", "c_proj", "fc1", "fc2"}


class _LowRank(nn.Module):
    """One (B, A) pair; `delta()` is the unscaled update B @ A in float32."""

    def __init__(self, out_features: int, in_features: int, rank: int):
        super().__init__()
        self.A = nn.Parameter(torch.empty(rank, in_features))
        self.B = nn.Parameter(torch.zeros(out_features, rank))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def delta(self) -> torch.Tensor:
        # Keep the product in float32 even under autocast: small updates
        # multiplied in float16 lose precision.
        with torch.autocast(device_type=self.A.device.type, enabled=False):
            return self.B.float() @ self.A.float()


class LoRAWeight(nn.Module):
    """Parametrization of a 2-D weight: W -> W + gain * (alpha / r) * update.

    `slices` selects which row blocks get an adapter. A plain linear layer has
    one block (slices=("w",)); stacked attention projections have three
    (q, k, v) and usually adapt q and v only.
    """

    def __init__(self, weight_shape: tuple[int, int], rank: int, alpha: float,
                 layout: tuple[str, ...] = ("w",), slices: tuple[str, ...] = ("w",)):
        super().__init__()
        out_total, in_features = weight_shape
        if out_total % len(layout):
            raise ValueError(f"weight with {out_total} rows cannot hold {len(layout)} equal blocks")
        unknown = set(slices) - set(layout)
        if unknown:
            raise ValueError(f"slices {sorted(unknown)} not in layout {layout}")
        self.layout = tuple(layout)
        self.block = out_total // len(layout)
        self.scaling = alpha / rank
        self.gain = 1.0
        self.adapters = nn.ModuleDict({s: _LowRank(self.block, in_features, rank)
                                       for s in layout if s in slices})

    def update(self) -> torch.Tensor:
        parts = []
        for name in self.layout:
            if name in self.adapters:
                parts.append(self.adapters[name].delta())
            else:
                ref = next(iter(self.adapters.values())).A
                parts.append(ref.new_zeros(self.block, ref.shape[1], dtype=torch.float32))
        full = parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)
        return full * (self.scaling * self.gain)

    def forward(self, weight: torch.Tensor) -> torch.Tensor:
        return weight + self.update().to(weight.dtype)


def _tower(name: str) -> str:
    return "visual" if name.startswith("visual.") else "text"


def find_targets(model: nn.Module, targets: tuple[str, ...], towers: tuple[str, ...]
                 ) -> Iterator[tuple[str, nn.Module, str, tuple[str, ...], tuple[str, ...]]]:
    """Yield (module name, module, tensor name, layout, slices) for every weight to adapt."""
    attn = tuple(s for s in ATTN_SLICES if s in targets)
    for name, module in model.named_modules():
        if not any(marker in f".{name}." for marker in BLOCK_MARKERS) or _tower(name) not in towers:
            continue
        leaf = name.rsplit(".", 1)[-1]
        if isinstance(module, nn.MultiheadAttention):
            if attn and module.in_proj_weight is not None:
                yield name, module, "in_proj_weight", ATTN_SLICES, attn
        elif isinstance(module, nn.Linear):
            stacked = module.out_features == 3 * module.in_features
            if leaf == "qkv" and stacked and attn:
                yield name, module, "weight", ATTN_SLICES, attn
            elif "out" in targets and (leaf == "out_proj" or (leaf == "proj" and name.endswith("attn.proj"))):
                yield name, module, "weight", ("w",), ("w",)
            elif "mlp" in targets and leaf in MLP_LEAVES:
                yield name, module, "weight", ("w",), ("w",)


def inject_lora(model: nn.Module, rank: int, alpha: float,
                targets: tuple[str, ...] = ("q", "v"),
                towers: tuple[str, ...] = ("visual", "text")) -> list[str]:
    """Freeze the model and attach adapters. Returns the adapted tensor names."""
    model.requires_grad_(False)
    adapted = []
    for name, module, tensor, layout, slices in list(find_targets(model, targets, towers)):
        weight = getattr(module, tensor)
        param = LoRAWeight(tuple(weight.shape), rank, alpha, layout, slices).to(weight.device)
        parametrize.register_parametrization(module, tensor, param)
        adapted.append(f"{name}.{tensor}")
    if not adapted:
        raise ValueError(f"no weights matched targets={targets} towers={towers}")
    return adapted


def lora_modules(model: nn.Module) -> Iterator[tuple[str, nn.Module, str, LoRAWeight]]:
    for name, module in model.named_modules():
        if not parametrize.is_parametrized(module):
            continue
        for tensor, plist in module.parametrizations.items():
            for p in plist:
                if isinstance(p, LoRAWeight):
                    yield name, module, tensor, p


def lora_parameters(model: nn.Module) -> list[nn.Parameter]:
    return [p for _, _, _, lw in lora_modules(model) for p in lw.parameters()]


def count_parameters(model: nn.Module) -> dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    lora = sum(p.numel() for p in lora_parameters(model))
    return {"total": total - lora, "trainable": trainable, "lora": lora}


def set_gain(model: nn.Module, gain: float) -> None:
    for _, _, _, lw in lora_modules(model):
        lw.gain = float(gain)


def adapter_state_dict(model: nn.Module) -> "OrderedDict[str, torch.Tensor]":
    """Only the adapter tensors (a few MB), keyed by their names in the model."""
    return OrderedDict((k, v.detach().cpu().clone()) for k, v in model.state_dict().items()
                       if ".parametrizations." in k and ".adapters." in k)


def load_adapter_state_dict(model: nn.Module, state: dict[str, torch.Tensor]) -> None:
    expected = set(adapter_state_dict(model))
    if set(state) != expected:
        missing, extra = sorted(expected - set(state))[:3], sorted(set(state) - expected)[:3]
        raise ValueError(f"adapter does not match the model: missing {missing}, unexpected {extra}")
    model.load_state_dict(state, strict=False)


@torch.no_grad()
def merged_state_dict(model: nn.Module, gain: float = 1.0) -> "OrderedDict[str, torch.Tensor]":
    """A state dict with the original keys and the adapters folded into the weights.

    The model is left unchanged. `gain` scales every update: 0 gives back the
    pretrained weights, 1 the fine-tuned ones.
    """
    merged: dict[str, torch.Tensor] = {}
    previous = []
    for name, module, tensor, lw in lora_modules(model):
        previous.append((lw, lw.gain))
        lw.gain = float(gain)
    try:
        for name, module, tensor, lw in lora_modules(model):
            merged[f"{name}.{tensor}"] = getattr(module, tensor).detach().float().cpu().clone()
    finally:
        for lw, old in previous:
            lw.gain = old
    out: "OrderedDict[str, torch.Tensor]" = OrderedDict()
    for key, value in model.state_dict().items():
        if ".parametrizations." not in key:
            out[key] = value.detach().cpu().clone()
        elif key.endswith(".original"):
            # "<module>.parametrizations.<tensor>.original" -> "<module>.<tensor>"
            module_name, _, rest = key.partition(".parametrizations.")
            out[f"{module_name}.{rest[: -len('.original')]}"] = merged[f"{module_name}.{rest[: -len('.original')]}"]
    return out
