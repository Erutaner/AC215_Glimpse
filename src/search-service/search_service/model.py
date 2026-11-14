"""Load the fine-tuned retrieval model without downloading pretrained weights.

The fine-tuned checkpoint (`merged.pt`, written by src/model-finetune) is a
complete state dict: every weight of the model with the LoRA update folded in.
So the architecture is built empty (`pretrained=None`) and filled from the
checkpoint. Only the image preprocessing has to come from the pretrained
config (mean, std, interpolation, resize mode); open_clip keeps that in its
registry, so nothing is fetched from the Hugging Face Hub.

This produces exactly the embeddings glimpse-eval produces for the same
checkpoint (checked to 0.0 difference on images and captions).

The tokenizer is the one exception: SigLIP's comes from the Hub through
transformers. The Docker images copy it into the Hugging Face cache at build
time and run with HF_HUB_OFFLINE=1.
"""

from __future__ import annotations

import contextlib
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np

log = logging.getLogger("glimpse.search.model")

# Same names as glimpse-eval's REGISTRY, so a run's config.model can be used as is.
REGISTRY: dict[str, tuple[str, str]] = {
    "clip-vit-b32": ("ViT-B-32-quickgelu", "openai"),
    "clip-vit-l14": ("ViT-L-14-quickgelu", "openai"),
    "openclip-vit-b32-laion2b": ("ViT-B-32", "laion2b_s34b_b79k"),
    "siglip-vit-b16": ("ViT-B-16-SigLIP", "webli"),
}

def resolve(name: str) -> tuple[str, str]:
    """Model name -> (open_clip architecture, pretrained tag)."""
    if name in REGISTRY:
        return REGISTRY[name]
    if name.startswith("open_clip:"):
        _, arch, tag = name.split(":", 2)
        return arch, tag
    raise KeyError(f"unknown model {name!r}; choose from {sorted(REGISTRY)} or open_clip:<arch>:<tag>")


def l2_normalize(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x / np.clip(np.linalg.norm(x, axis=1, keepdims=True), 1e-12, None)


def _load_state(path: str | Path) -> dict:
    import torch

    state = torch.load(str(path), map_location="cpu", weights_only=True)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    return {k.removeprefix("module."): v for k, v in state.items()}


@dataclass
class Encoder:
    """Text and (optionally) image encoder returning L2-normalised float32 vectors."""

    name: str
    arch: str
    model: object
    tokenizer: object
    preprocess: object | None
    device: str

    @property
    def dim(self) -> int:
        return int(self.encode_texts(["a photo"]).shape[1])

    def _autocast(self):
        import torch

        if self.device.startswith("cuda"):
            return torch.autocast("cuda", dtype=torch.float16)
        return contextlib.nullcontext()

    def encode_texts(self, texts: list[str], batch_size: int = 256) -> np.ndarray:
        import torch

        out = []
        for s in range(0, len(texts), batch_size):
            tokens = self.tokenizer(texts[s:s + batch_size]).to(self.device)
            with torch.no_grad(), self._autocast():
                out.append(self.model.encode_text(tokens).float().cpu().numpy())
        return l2_normalize(np.concatenate(out)) if out else np.zeros((0, 0), np.float32)

    def encode_pil(self, images: list) -> np.ndarray:
        """Embed already-decoded PIL images (one batch)."""
        import torch

        if self.preprocess is None:
            raise RuntimeError("this encoder was loaded without its image tower")
        batch = torch.stack([self.preprocess(im) for im in images]).to(self.device)
        with torch.no_grad(), self._autocast():
            feats = self.model.encode_image(batch)
        return l2_normalize(feats.float().cpu().numpy())


def load_encoder(name: str, checkpoint: str | Path, device: str | None = None,
                 text_only: bool = False) -> Encoder:
    """Build `name` empty and fill it from `checkpoint`.

    With text_only=True the checkpoint may hold only the text tower (see
    save_text_tower) and the image tower is dropped, which halves memory.
    """
    import open_clip
    import torch

    arch, tag = resolve(name)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    pc = open_clip.get_pretrained_cfg(arch, tag) or {}
    kwargs = {}
    if pc.get("mean"):
        kwargs.update(image_mean=pc["mean"], image_std=pc["std"])
    if pc.get("interpolation"):
        kwargs["image_interpolation"] = pc["interpolation"]
    if pc.get("resize_mode"):
        kwargs["image_resize_mode"] = pc["resize_mode"]
    model, _, preprocess = open_clip.create_model_and_transforms(arch, pretrained=None, **kwargs)
    state = _load_state(checkpoint)
    result = model.load_state_dict(state, strict=False)
    del state
    if result.unexpected_keys:
        raise ValueError(f"checkpoint has keys {arch} does not: {result.unexpected_keys[:5]}")
    missing = [k for k in result.missing_keys if not (text_only and k.startswith("visual."))]
    if missing:
        raise ValueError(f"checkpoint is missing {len(missing)} weights of {arch}, e.g. {missing[:5]}")
    if text_only:
        model.visual = None  # encode_text never touches it
        preprocess = None
    model = model.to(device).eval()
    log.info("loaded %s (%s) from %s on %s%s", name, arch, checkpoint, device,
             " [text tower only]" if text_only else "")
    return Encoder(name=name, arch=arch, model=model, tokenizer=open_clip.get_tokenizer(arch),
                   preprocess=preprocess, device=device)


def save_text_tower(encoder: Encoder, path: str | Path) -> Path:
    """Write only the weights encode_text needs (about half the checkpoint)."""
    import torch

    state = {k: v.detach().cpu() for k, v in encoder.model.state_dict().items() if not k.startswith("visual.")}
    path = Path(path)
    torch.save(state, path)
    return path
