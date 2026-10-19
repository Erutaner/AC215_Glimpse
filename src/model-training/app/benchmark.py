"""Zero-shot text<->image retrieval benchmarks on the standard test splits
(COCO Karpathy 5k, Flickr30k 1k), for several open_clip models.

These numbers are the floor for Glimpse: matching the published zero-shot
figures shows the pipeline is sound; MS3 fine-tuning has to beat them.
"""

from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path

import numpy as np
import open_clip
import torch
from datasets import load_dataset

log = logging.getLogger("glimpse.eval.benchmark")

# The repos ship a loading script (unsupported by datasets >= 3); the Hub's
# parquet conversion of the same split is used instead.
_HF = "https://huggingface.co/datasets/{repo}/resolve/refs%2Fconvert%2Fparquet/TEST/test/{part}.parquet"
DATASETS = {
    "coco_5k": [_HF.format(repo="nlphuji/mscoco_2014_5k_test_image_text_retrieval", part=p) for p in ("0000", "0001")],
    "flickr30k_1k": [_HF.format(repo="nlphuji/flickr_1k_test_image_text_retrieval", part="0000")],
}
MODELS = [
    ("ViT-B-32-quickgelu", "openai"),          # the one we deploy
    ("ViT-L-14-quickgelu", "openai"),
    ("ViT-B-16-SigLIP", "webli"),
]
# Published zero-shot text->image Recall@5 for the OpenAI weights on COCO 5k, for context
# (CLIP-as-service benchmark: https://clip-as-service.jina.ai/user-guides/benchmark/).
# Our pitch also quoted 41.3 % for Flickr30k from the same page; that figure does not
# correspond to the standard Flickr30k 1k test protocol (our measurements agree with
# the CLIP paper's Flickr30k zero-shot results), so it is not listed here.
PUBLISHED_T2I_R5 = {("ViT-B-32-quickgelu", "coco_5k"): 56.0, ("ViT-L-14-quickgelu", "coco_5k"): 61.0}


def _to_pil(value):
    """Parquet image columns arrive as PIL images or as {'bytes': ..., 'path': ...}."""
    if isinstance(value, dict):
        import io

        from PIL import Image

        return Image.open(io.BytesIO(value["bytes"]))
    return value


def recall_at_k(sims: np.ndarray, truth: list[list[int]], ks=(1, 5, 10)) -> dict[str, float]:
    """sims: queries x items. truth[q] = indices of correct items."""
    order = np.argsort(-sims, axis=1)[:, : max(ks)]
    out = {}
    for k in ks:
        hits = sum(1 for q, t in enumerate(truth) if set(order[q, :k]) & set(t))
        out[f"R@{k}"] = round(100.0 * hits / len(truth), 2)
    return out


def encode_images(model, preprocess, ds, device, batch=64):
    """Stream images out of the arrow-backed dataset batch by batch (never all in RAM)."""
    feats = []
    t0 = time.time()
    with torch.no_grad():
        for i in range(0, len(ds), batch):
            rows = ds[i : i + batch]["image"]
            x = torch.stack([preprocess(_to_pil(im).convert("RGB")) for im in rows]).to(device)
            if device == "cuda":
                x = x.half()
            f = model.encode_image(x).float()
            feats.append((f / f.norm(dim=-1, keepdim=True)).cpu())
            del x, rows
    return torch.cat(feats).numpy(), time.time() - t0


def encode_texts(model, tokenizer, texts, device, batch=512):
    feats = []
    t0 = time.time()
    with torch.no_grad():
        for i in range(0, len(texts), batch):
            f = model.encode_text(tokenizer(texts[i : i + batch]).to(device)).float()
            feats.append((f / f.norm(dim=-1, keepdim=True)).cpu())
    return torch.cat(feats).numpy(), time.time() - t0


def run(out_dir: Path, datasets: list[str] | None = None, models: list[tuple[str, str]] | None = None, limit: int | None = None) -> dict:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    results: dict = {"device": device, "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None, "runs": []}
    datasets = datasets or list(DATASETS)
    models = models or MODELS
    # One dataset at a time and one model at a time: the parquet stays memory-mapped
    # on disk and images are decoded per batch, so peak RAM is a few hundred MB.
    for name in datasets:
        urls = DATASETS[name]
        log.info("loading %s (%d parquet files)", name, len(urls))
        ds = load_dataset("parquet", data_files=urls, split="train")
        if limit:
            ds = ds.select(range(min(limit, len(ds))))
        caps = [list(c) for c in ds["caption"]]
        n_images = len(ds)
        flat = [c for cs in caps for c in cs]
        owner = [i for i, cs in enumerate(caps) for _ in cs]
        img_truth = [[j for j, o in enumerate(owner) if o == i] for i in range(n_images)]
        log.info("%s: %d images, %d captions", name, n_images, len(flat))

        for model_name, pretrained in models:
            log.info("model %s/%s on %s", model_name, pretrained, name)
            model, _, preprocess = open_clip.create_model_and_transforms(model_name, pretrained=pretrained, device=device)
            model.eval()
            if device == "cuda":
                model.half()
            tokenizer = open_clip.get_tokenizer(model_name)
            img_f, t_img = encode_images(model, preprocess, ds, device)
            txt_f, t_txt = encode_texts(model, tokenizer, flat, device)
            sims = txt_f @ img_f.T                                   # captions x images
            t2i = recall_at_k(sims, [[o] for o in owner])
            i2t = recall_at_k(sims.T, img_truth)
            run_result = {
                "model": model_name, "pretrained": pretrained, "dataset": name, "n_images": n_images, "n_captions": len(flat),
                "text_to_image": t2i, "image_to_text": i2t,
                "published_text_to_image_R@5": PUBLISHED_T2I_R5.get((model_name, name)),
                "image_encode_s": round(t_img, 1), "images_per_s": round(n_images / t_img, 1),
                "text_encode_s": round(t_txt, 1), "texts_per_s": round(len(flat) / t_txt, 1),
                "embed_dim": int(img_f.shape[1]),
            }
            log.info("%s %s: T2I %s | I2T %s | %.0f img/s", model_name, name, t2i, i2t, n_images / t_img)
            results["runs"].append(run_result)
            del model, img_f, txt_f, sims
            if device == "cuda":
                torch.cuda.empty_cache()
            (out_dir / "benchmark_retrieval.json").write_text(json.dumps(results, indent=2))   # partial results survive a crash
        del ds
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "benchmark_retrieval.json").write_text(json.dumps(results, indent=2))
    return results
