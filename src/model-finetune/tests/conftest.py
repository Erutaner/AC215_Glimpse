"""Tiny stand-ins for the real models, so the tests run on CPU in seconds.

`TinyClip` mirrors the module layout of open_clip's CLIP: the image tower is
under `visual.transformer.resblocks`, the text tower under
`transformer.resblocks`, attention is `nn.MultiheadAttention`, and the MLP
layers are named `c_fc` and `c_proj`. `TinyTimmClip` mirrors the timm ViT used
by SigLIP's image tower (`visual.trunk.blocks`, a single `qkv` linear layer).
"""

from __future__ import annotations

from collections import OrderedDict

import numpy as np
import pytest
import torch
from torch import nn

WIDTH, HEADS, EMBED, VOCAB, CONTEXT, IMAGE = 16, 2, 8, 64, 6, 16


class ResBlock(nn.Module):
    def __init__(self, width: int = WIDTH):
        super().__init__()
        self.ln_1 = nn.LayerNorm(width)
        self.attn = nn.MultiheadAttention(width, HEADS)
        self.ln_2 = nn.LayerNorm(width)
        self.mlp = nn.Sequential(OrderedDict([
            ("c_fc", nn.Linear(width, 2 * width)), ("gelu", nn.GELU()), ("c_proj", nn.Linear(2 * width, width))]))

    def forward(self, x):
        y = self.ln_1(x)
        x = x + self.attn(y, y, y, need_weights=False)[0]
        return x + self.mlp(self.ln_2(x))


class Transformer(nn.Module):
    def __init__(self, layers: int = 2):
        super().__init__()
        self.resblocks = nn.ModuleList([ResBlock() for _ in range(layers)])

    def forward(self, x):          # (sequence, batch, width), like open_clip
        for block in self.resblocks:
            x = block(x)
        return x


class Visual(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, WIDTH, kernel_size=8, stride=8, bias=False)
        self.transformer = Transformer()
        self.proj = nn.Parameter(torch.randn(WIDTH, EMBED) * 0.1)

    def forward(self, images):
        x = self.conv1(images).flatten(2).permute(2, 0, 1)
        return self.transformer(x).mean(0) @ self.proj


class TimmAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(WIDTH, 3 * WIDTH)
        self.proj = nn.Linear(WIDTH, WIDTH)

    def forward(self, x):          # (batch, sequence, width), like timm
        b, n, c = x.shape
        q, k, v = self.qkv(x).reshape(b, n, 3, HEADS, c // HEADS).permute(2, 0, 3, 1, 4)
        attn = (q @ k.transpose(-2, -1) / (c // HEADS) ** 0.5).softmax(-1)
        return self.proj((attn @ v).transpose(1, 2).reshape(b, n, c))


class TimmBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1, self.attn, self.norm2 = nn.LayerNorm(WIDTH), TimmAttention(), nn.LayerNorm(WIDTH)
        self.mlp = nn.Sequential(OrderedDict([
            ("fc1", nn.Linear(WIDTH, 2 * WIDTH)), ("act", nn.GELU()), ("fc2", nn.Linear(2 * WIDTH, WIDTH))]))

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class TimmVisual(nn.Module):
    def __init__(self):
        super().__init__()
        self.trunk = nn.Module()
        self.trunk.patch = nn.Conv2d(3, WIDTH, kernel_size=8, stride=8)
        self.trunk.blocks = nn.Sequential(TimmBlock(), TimmBlock())
        self.trunk.head = nn.Linear(WIDTH, EMBED)

    def forward(self, images):
        x = self.trunk.patch(images).flatten(2).transpose(1, 2)
        return self.trunk.head(self.trunk.blocks(x).mean(1))


class TinyClip(nn.Module):
    def __init__(self, visual: nn.Module | None = None, logit_bias: bool = False):
        super().__init__()
        self.visual = visual or Visual()
        self.token_embedding = nn.Embedding(VOCAB, WIDTH)
        self.transformer = Transformer()
        self.text_projection = nn.Parameter(torch.randn(WIDTH, EMBED) * 0.1)
        self.logit_scale = nn.Parameter(torch.tensor(np.log(10.0), dtype=torch.float32))
        self.logit_bias = nn.Parameter(torch.tensor(-2.0)) if logit_bias else None

    def encode_image(self, images, normalize: bool = False):
        feats = self.visual(images)
        return nn.functional.normalize(feats, dim=-1) if normalize else feats

    def encode_text(self, tokens, normalize: bool = False):
        x = self.token_embedding(tokens).permute(1, 0, 2)
        feats = self.transformer(x).mean(0) @ self.text_projection
        return nn.functional.normalize(feats, dim=-1) if normalize else feats


class TinyTimmClip(TinyClip):
    def __init__(self):
        super().__init__(visual=TimmVisual(), logit_bias=True)


def tiny_tokenizer(texts: list[str]) -> torch.Tensor:
    import zlib

    out = torch.zeros(len(texts), CONTEXT, dtype=torch.long)
    for i, text in enumerate(texts):
        for j, word in enumerate(text.lower().split()[:CONTEXT]):
            out[i, j] = 1 + zlib.crc32(word.encode()) % (VOCAB - 1)
    return out


def tiny_transform(image) -> torch.Tensor:
    arr = np.asarray(image.convert("RGB").resize((IMAGE, IMAGE)), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1)


def tiny_builder(name: str):
    """Same return shape as app.train.build_model; the seed makes every call
    return the same 'pretrained' weights."""
    state = torch.random.get_rng_state()
    torch.manual_seed(1234)
    model = TinyTimmClip() if name == "tiny-timm" else TinyClip()
    torch.random.set_rng_state(state)
    return model, tiny_transform, tiny_transform, tiny_tokenizer


@pytest.fixture
def inputs():
    g = torch.Generator().manual_seed(7)
    return torch.rand(4, 3, IMAGE, IMAGE, generator=g), torch.randint(1, VOCAB, (4, CONTEXT), generator=g)


@pytest.fixture
def caption_library(tmp_path):
    """40 small images, three captions each, plus their manifest."""
    import json

    from PIL import Image

    rng = np.random.default_rng(3)
    colors = ["red", "green", "blue", "yellow", "purple", "orange", "white", "black"]
    folder = tmp_path / "images"
    folder.mkdir()
    lines = []
    for i in range(40):
        pixels = rng.integers(0, 255, size=(24, 32, 3), dtype=np.uint8)
        Image.fromarray(pixels).save(folder / f"img{i:03d}.jpg", quality=90)
        color = colors[i % len(colors)]
        lines.append(json.dumps({
            "image_id": f"id{i:03d}", "image": f"gs://bucket/data/img{i:03d}.jpg",
            "captions": [f"a {color} sign number {i}", f"sign {i} says {color}", f"{color} text {i}"]}))
    manifest = tmp_path / "train.jsonl"
    manifest.write_text("\n".join(lines) + "\n")
    return {"manifest": str(manifest), "images": str(folder), "root": tmp_path}
