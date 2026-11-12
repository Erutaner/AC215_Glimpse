"""One encoder interface over CLIP, OpenCLIP and SigLIP.

The candidate models use different image preprocessing (resize, crop,
normalisation constants) and different tokenizers (CLIP BPE vs. SigLIP
SentencePiece). Each encoder loads the preprocessing and tokenizer that match
its own weights, so the comparison is fair. Every encoder returns
L2-normalised float32 vectors.

Names in REGISTRY are the four candidates. Any other open_clip model can be
used as "open_clip:<arch>:<pretrained-tag>". A fine-tuned model is the base
name plus --checkpoint (a state dict with LoRA weights already merged).
"""

from __future__ import annotations

import hashlib
import time
from pathlib import Path
from typing import Callable, Protocol

import numpy as np
from PIL import Image

REGISTRY: dict[str, tuple[str, str]] = {
    "clip-vit-b32": ("ViT-B-32-quickgelu", "openai"),
    "clip-vit-l14": ("ViT-L-14-quickgelu", "openai"),
    "openclip-vit-b32-laion2b": ("ViT-B-32", "laion2b_s34b_b79k"),
    "siglip-vit-b16": ("ViT-B-16-SigLIP", "webli"),
}

_EXTRA: dict[str, Callable[..., "Encoder"]] = {}


class Encoder(Protocol):
    name: str
    fingerprint: str

    def encode_images(self, paths: list[str]) -> np.ndarray: ...

    def encode_texts(self, texts: list[str]) -> np.ndarray: ...


def register(name: str, factory: Callable[..., "Encoder"]) -> None:
    """Add an encoder (used by tests and for experimental models)."""
    _EXTRA[name] = factory


def available() -> list[str]:
    return sorted(REGISTRY) + sorted(_EXTRA)


def open_image(path: str) -> Image.Image:
    if "://" in path:
        import fsspec  # optional: gs://, s3://, https://

        with fsspec.open(path, "rb") as f:
            with Image.open(f) as img:
                img.load()
                return img.convert("RGB")
    else:
        with Image.open(path) as img:
            img.load()
            return img.convert("RGB")


def l2_normalize(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.clip(norms, 1e-12, None)


def file_digest(path: str | Path, n: int = 16) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()[:n]


class OpenClipEncoder:
    def __init__(self, name: str, arch: str, pretrained: str, checkpoint: str | None = None,
                 device: str | None = None, batch_size: int = 64, num_workers: int = 4):
        import torch
        import open_clip

        self.torch = torch
        self.name = name
        self.arch, self.pretrained = arch, pretrained
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.batch_size = batch_size
        self.num_workers = num_workers
        model, _, preprocess = open_clip.create_model_and_transforms(
            arch, pretrained=pretrained, device=self.device)
        self.load_report = None
        ckpt_tag = "base"
        if checkpoint:
            state = torch.load(checkpoint, map_location="cpu")
            if isinstance(state, dict) and "state_dict" in state:
                state = state["state_dict"]
            state = {k.removeprefix("module."): v for k, v in state.items()}
            res = model.load_state_dict(state, strict=False)
            self.load_report = {"missing": list(res.missing_keys), "unexpected": list(res.unexpected_keys)}
            if res.unexpected_keys or len(res.missing_keys) > 0.5 * len(model.state_dict()):
                raise ValueError(f"checkpoint does not match {arch}: {self.load_report}")
            ckpt_tag = file_digest(checkpoint)
        self.model = model.to(self.device).eval()
        self.preprocess = preprocess
        self.tokenizer = open_clip.get_tokenizer(arch)
        self.fingerprint = f"open_clip:{arch}:{pretrained}:{ckpt_tag}:v{open_clip.__version__}"

    def _autocast(self):
        if self.device.startswith("cuda"):
            return self.torch.autocast("cuda", dtype=self.torch.float16)
        import contextlib
        return contextlib.nullcontext()

    def encode_images(self, paths: list[str]) -> np.ndarray:
        torch = self.torch
        from concurrent.futures import ThreadPoolExecutor

        out = []
        with ThreadPoolExecutor(self.num_workers) as pool:
            for s in range(0, len(paths), self.batch_size):
                imgs = list(pool.map(open_image, paths[s:s + self.batch_size]))
                try:
                    batch = torch.stack([self.preprocess(im) for im in imgs]).to(self.device)
                finally:
                    for im in imgs:
                        im.close()
                with torch.no_grad(), self._autocast():
                    feats = self.model.encode_image(batch)
                out.append(feats.float().cpu().numpy())
                del batch, feats
        return l2_normalize(np.concatenate(out))

    def encode_texts(self, texts: list[str]) -> np.ndarray:
        torch = self.torch
        out = []
        for s in range(0, len(texts), self.batch_size * 4):
            tok = self.tokenizer(texts[s:s + self.batch_size * 4]).to(self.device)
            with torch.no_grad(), self._autocast():
                feats = self.model.encode_text(tok)
            out.append(feats.float().cpu().numpy())
        return l2_normalize(np.concatenate(out))


def get_encoder(name: str, checkpoint: str | None = None, **kwargs) -> Encoder:
    if name in _EXTRA:
        return _EXTRA[name](checkpoint=checkpoint, **kwargs)
    if name in REGISTRY:
        arch, tag = REGISTRY[name]
        return OpenClipEncoder(name, arch, tag, checkpoint=checkpoint, **kwargs)
    if name.startswith("open_clip:"):
        _, arch, tag = name.split(":", 2)
        return OpenClipEncoder(name, arch, tag, checkpoint=checkpoint, **kwargs)
    raise KeyError(f"unknown model {name!r}; choose from {available()} or open_clip:<arch>:<tag>")


class Timer:
    def __init__(self):
        self.seconds = 0.0

    def __enter__(self):
        self._t = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.seconds = time.perf_counter() - self._t
