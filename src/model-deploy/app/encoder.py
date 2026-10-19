"""CLIP encoder wrapper: loads one open_clip model and exposes batched,
L2-normalised image and text embeddings plus an optional aesthetic score."""

from __future__ import annotations

import io
import logging
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import open_clip
import torch
from PIL import Image, ImageOps

try:  # HEIC/HEIF support (iPhone photos)
    import pillow_heif

    pillow_heif.register_heif_opener()
except Exception:  # pragma: no cover - optional
    pass

log = logging.getLogger("glimpse.embed")

AESTHETIC_HEADS = {
    # open_clip model name -> bundled LAION linear head (expects normalised features)
    "ViT-B-32": "sa_0_4_vit_b_32_linear.pth",
    "ViT-B-32-quickgelu": "sa_0_4_vit_b_32_linear.pth",
}


def pick_device(requested: str) -> str:
    if requested and requested != "auto":
        return requested
    return "cuda" if torch.cuda.is_available() else "cpu"


@dataclass
class EncoderInfo:
    model: str
    pretrained: str
    device: str
    dim: int
    aesthetic_head: bool
    cuda_available: bool
    gpu_name: str | None


class ClipEncoder:
    def __init__(self, model_name: str, pretrained: str, device: str, weights_dir: Path):
        self.model_name = model_name
        self.pretrained = pretrained
        self.device = pick_device(device)
        self.lock = threading.Lock()  # one forward pass at a time

        t0 = time.time()
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained, device=self.device
        )
        self.model.eval()
        self.tokenizer = open_clip.get_tokenizer(model_name)
        self.use_fp16 = self.device == "cuda"
        if self.use_fp16:
            self.model.half()

        with torch.no_grad():
            self.dim = int(self.model.encode_text(self.tokenizer(["probe"]).to(self.device)).shape[-1])

        self.aesthetic = self._load_aesthetic_head(weights_dir)
        log.info(
            "loaded %s/%s on %s (dim=%d, fp16=%s, aesthetic=%s) in %.1fs",
            model_name, pretrained, self.device, self.dim, self.use_fp16, self.aesthetic is not None,
            time.time() - t0,
        )

    # ---- loading -----------------------------------------------------------

    def _load_aesthetic_head(self, weights_dir: Path) -> torch.nn.Linear | None:
        fname = AESTHETIC_HEADS.get(self.model_name)
        if not fname:
            return None
        path = weights_dir / fname
        if not path.exists():
            log.warning("aesthetic head %s not found; aesthetic scores disabled", path)
            return None
        state = torch.load(path, map_location="cpu")
        head = torch.nn.Linear(self.dim, 1)
        if isinstance(state, torch.nn.Module):
            head = state
        else:
            head.load_state_dict(state)
        head.eval()
        return head

    def info(self) -> EncoderInfo:
        return EncoderInfo(
            model=self.model_name,
            pretrained=self.pretrained,
            device=self.device,
            dim=self.dim,
            aesthetic_head=self.aesthetic is not None,
            cuda_available=torch.cuda.is_available(),
            gpu_name=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        )

    # ---- images ------------------------------------------------------------

    @staticmethod
    def load_image(source: bytes | str | os.PathLike) -> Image.Image:
        img = Image.open(io.BytesIO(source)) if isinstance(source, (bytes, bytearray)) else Image.open(source)
        img = ImageOps.exif_transpose(img)  # honour EXIF orientation
        return img.convert("RGB")

    def encode_images(self, images: list[Image.Image], batch_size: int = 32) -> tuple[np.ndarray, np.ndarray | None]:
        feats: list[torch.Tensor] = []
        with self.lock, torch.no_grad():
            for i in range(0, len(images), batch_size):
                batch = torch.stack([self.preprocess(im) for im in images[i : i + batch_size]]).to(self.device)
                if self.use_fp16:
                    batch = batch.half()
                f = self.model.encode_image(batch).float()
                f = f / f.norm(dim=-1, keepdim=True)
                feats.append(f.cpu())
        if not feats:
            return np.zeros((0, self.dim), dtype=np.float32), None
        all_feats = torch.cat(feats)
        aesthetic = None
        if self.aesthetic is not None:
            with torch.no_grad():
                aesthetic = self.aesthetic(all_feats).squeeze(-1).numpy().astype(np.float32)
        return all_feats.numpy().astype(np.float32), aesthetic

    # ---- text --------------------------------------------------------------

    def encode_texts(self, texts: list[str], batch_size: int = 256) -> np.ndarray:
        feats: list[torch.Tensor] = []
        with self.lock, torch.no_grad():
            for i in range(0, len(texts), batch_size):
                tokens = self.tokenizer(texts[i : i + batch_size]).to(self.device)
                f = self.model.encode_text(tokens).float()
                f = f / f.norm(dim=-1, keepdim=True)
                feats.append(f.cpu())
        if not feats:
            return np.zeros((0, self.dim), dtype=np.float32)
        return torch.cat(feats).numpy().astype(np.float32)
