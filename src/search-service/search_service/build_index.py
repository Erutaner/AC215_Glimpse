"""Embed a photo collection with the fine-tuned model and write an index bundle.

    python -m search_service.build_index \\
        --checkpoint gs://glimpse-512102-data/runs/ms3-siglip-b16-r64/merged.pt \\
        --model siglip-vit-b16 \\
        --manifest textcaps_train=gs://.../train.jsonl --manifest coco_karpathy5k=gs://.../coco.jsonl \\
        --eval-sources coco_karpathy5k \\
        --out gs://glimpse-512102-data/indexes/<name>

Manifests are the team's evaluation format (one JSON line per image with
`image` and `captions`). Images are read with a pool of threads while the GPU
embeds the previous batch, so the job measures real end-to-end throughput.

The bundle written to --out:

    index.faiss, items.jsonl  the HNSW index and one metadata line per photo
    text_encoder.pt           the text tower of the same checkpoint (for queries)
    embeddings.npy            the raw image vectors, float32, index order
    bundle.json               model, data versions, index parameters and every
                              measurement below

Measurements (all in bundle.json["stats"]):

    throughput   images/s end to end and for the encoder alone, I/O wait
    index        HNSW build time, recall@10 against exact search, latency
    retrieval    text-to-image Recall@1/5/10 and MRR of every caption of the
                 --eval-sources photos, searched against the whole collection
                 and against their own set only (comparable with glimpse-eval)
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import logging
import os
import platform
import tempfile
import time
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from . import logs, storage
from .index import SearchIndex, query_latency_ms, recall_at_k_vs_exact
from .model import load_encoder, save_text_tower

log = logging.getLogger("glimpse.search.build")


# --------------------------------------------------------------------------- data

def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_manifests(specs: dict[str, str], work: Path, limit: int = 0) -> tuple[list[dict], dict]:
    """Photos from every manifest, deduplicated by image path, in a fixed order."""
    photos, seen, versions = [], set(), {}
    for source, uri in specs.items():
        local = storage.fetch(uri, work / "manifests" / f"{source}.jsonl")
        raw = local.read_bytes()
        versions[source] = {"uri": uri, "sha256": hashlib.sha256(raw).hexdigest()}
        n = 0
        for line in raw.decode("utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            image = str(rec["image"])
            if image in seen:
                continue
            seen.add(image)
            photos.append({"image_id": str(rec.get("image_id", len(photos))), "source": source,
                           "image": image, "captions": [str(c) for c in rec.get("captions") or []]})
            n += 1
            if limit and n >= limit:
                break
        versions[source]["images"] = n
        log.info("manifest %s: %d photos", source, n, extra={"source": source, "photos": n})
    return photos, versions


def make_loader(access: str):
    """Return path -> PIL image (or None when the file cannot be read)."""
    from PIL import Image

    def read_bytes(path: str) -> bytes:
        if storage.is_gcs(path) and access == "gcs":
            from google.cloud import storage as gcs

            bucket, _, key = path[len("gs://"):].partition("/")
            return gcs.Client().bucket(bucket).blob(key).download_as_bytes()
        if storage.is_gcs(path) or path.startswith(("http://", "https://")):
            with urllib.request.urlopen(storage.public_url(path), timeout=60) as r:
                return r.read()
        return Path(path).read_bytes()

    def load(path: str):
        for attempt in range(3):
            try:
                with Image.open(io.BytesIO(read_bytes(path))) as img:
                    return img.convert("RGB")
            except Exception as exc:  # network blips: retry, then give up on this photo
                if attempt == 2:
                    log.warning("cannot read %s: %s", path, exc, extra={"image": path})
                    return None
                time.sleep(0.5 * (attempt + 1))
        return None

    return load


def embed_photos(encoder, photos: list[dict], batch_size: int, workers: int, access: str):
    """Embed every photo; decoding of batch i+1 overlaps the encoding of batch i."""
    load = make_loader(access)
    paths = [p["image"] for p in photos]
    vectors, kept, failed = [], [], []
    io_wait = encode = 0.0
    start = time.perf_counter()
    batches = [list(range(s, min(s + batch_size, len(paths)))) for s in range(0, len(paths), batch_size)]
    with ThreadPoolExecutor(workers) as pool:
        pending = [pool.submit(load, paths[i]) for i in batches[0]] if batches else []
        for b, batch in enumerate(batches):
            t = time.perf_counter()
            images = [f.result() for f in pending]
            io_wait += time.perf_counter() - t
            if b + 1 < len(batches):
                pending = [pool.submit(load, paths[i]) for i in batches[b + 1]]
            good = [(i, im) for i, im in zip(batch, images) if im is not None]
            failed += [photos[i]["image"] for i, im in zip(batch, images) if im is None]
            if good:
                t = time.perf_counter()
                vectors.append(encoder.encode_pil([im for _, im in good]))
                encode += time.perf_counter() - t
                kept += [i for i, _ in good]
            for _, im in good:
                im.close()
            done = sum(len(x) for x in batches[:b + 1])
            if b % 20 == 0 or b + 1 == len(batches):
                elapsed = time.perf_counter() - start
                log.info("embedded %d/%d photos (%.1f/s)", done, len(paths), done / max(elapsed, 1e-9),
                         extra={"event": "progress", "done": done, "total": len(paths)})
    total = time.perf_counter() - start
    stats = {
        "photos": len(paths), "embedded": len(kept), "failed": len(failed), "failed_examples": failed[:20],
        "batch_size": batch_size, "loader_threads": workers, "image_access": access,
        "seconds_total": round(total, 2), "seconds_encoder": round(encode, 2), "seconds_io_wait": round(io_wait, 2),
        "images_per_second": round(len(kept) / max(total, 1e-9), 1),
        "encoder_images_per_second": round(len(kept) / max(encode, 1e-9), 1),
    }
    return (np.concatenate(vectors) if vectors else np.zeros((0, 0), np.float32)), kept, stats


# ---------------------------------------------------------------------- measures

def retrieval_metrics(gallery: np.ndarray, queries: np.ndarray, truth: np.ndarray,
                      allowed: np.ndarray | None = None, chunk: int = 2048) -> dict:
    """Text-to-image ranks of the true photo for every caption (exact search).

    `allowed` (bool per gallery item) restricts the gallery, e.g. to the
    caption's own dataset, which makes the numbers comparable to glimpse-eval.
    """
    ranks = np.empty(len(queries), dtype=np.int64)
    for s in range(0, len(queries), chunk):
        sims = queries[s:s + chunk] @ gallery.T
        if allowed is not None:
            sims[:, ~allowed] = -np.inf
        true = sims[np.arange(len(sims)), truth[s:s + chunk]]
        ranks[s:s + chunk] = (sims > true[:, None]).sum(axis=1) + 1
    return {"queries": int(len(ranks)), "gallery": int(gallery.shape[0] if allowed is None else allowed.sum()),
            "R@1": round(100 * float((ranks <= 1).mean()), 2), "R@5": round(100 * float((ranks <= 5).mean()), 2),
            "R@10": round(100 * float((ranks <= 10).mean()), 2), "MRR": round(float((1.0 / ranks).mean()), 4),
            "median_rank": float(np.median(ranks))}


def evaluate_retrieval(encoder, photos: list[dict], vectors: np.ndarray, sources: list[str]) -> dict:
    out = {}
    src = np.array([p["source"] for p in photos])
    for source in sources:
        idx = np.flatnonzero(src == source)
        if not len(idx):
            continue
        captions, truth = [], []
        for i in idx:
            for c in photos[i]["captions"]:
                captions.append(c)
                truth.append(i)
        if not captions:
            continue
        t = time.perf_counter()
        q = encoder.encode_texts(captions)
        text_seconds = time.perf_counter() - t
        truth = np.asarray(truth)
        out[source] = {
            "whole_collection": retrieval_metrics(vectors, q, truth),
            "own_set_only": retrieval_metrics(vectors, q, truth, allowed=(src == source)),
            "text_encoder_captions_per_second": round(len(captions) / max(text_seconds, 1e-9), 1),
        }
        log.info("retrieval %s: R@5 %.2f over %d photos, %.2f over its own %d",
                 source, out[source]["whole_collection"]["R@5"], len(vectors),
                 out[source]["own_set_only"]["R@5"], int((src == source).sum()),
                 extra={"event": "retrieval", "source": source})
    return out


# -------------------------------------------------------------------------- main

def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="python -m search_service.build_index", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True, help="merged.pt of a fine-tuning run (gs://, https:// or a path)")
    p.add_argument("--model", default="siglip-vit-b16", help="the run's config.model")
    p.add_argument("--manifest", action="append", required=True, metavar="NAME=URI",
                   help="a photo set; repeat for several")
    p.add_argument("--eval-sources", default="", help="comma-separated sets whose captions are scored")
    p.add_argument("--out", required=True, help="bundle folder (gs://... or a local path)")
    p.add_argument("--limit", type=int, default=0, help="first N photos of each set (smoke runs); 0 = all")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--workers", type=int, default=32, help="image-loading threads")
    p.add_argument("--image-access", choices=["https", "gcs"], default="https",
                   help="read gs:// images over public HTTPS (no credentials) or the GCS API")
    p.add_argument("--hnsw-m", type=int, default=32)
    p.add_argument("--ef-construction", type=int, default=200)
    p.add_argument("--ef-search", type=int, default=128)
    p.add_argument("--recall-queries", type=int, default=2000, help="queries used to compare HNSW with exact search")
    p.add_argument("--no-embeddings", action="store_true", help="do not upload embeddings.npy")
    p.add_argument("--device", default=None)
    args = p.parse_args(argv)
    specs = {}
    for item in args.manifest:
        name, _, uri = item.partition("=")
        if not uri:
            p.error(f"--manifest {item!r} must look like NAME=URI")
        specs[name] = uri
    args.specs = specs
    args.eval_list = [s for s in args.eval_sources.split(",") if s.strip()]
    unknown = set(args.eval_list) - set(specs)
    if unknown:
        p.error(f"--eval-sources not among the manifests: {sorted(unknown)}")
    return args


def build(args: argparse.Namespace, work: Path) -> dict:
    t0 = time.perf_counter()
    ckpt = args.checkpoint
    if "://" in ckpt and not Path(ckpt).exists():
        log.info("downloading checkpoint %s", ckpt)
        ckpt = str(storage.fetch(ckpt, work / "merged.pt"))
    ckpt_sha = sha256_file(ckpt)
    encoder = load_encoder(args.model, ckpt, device=args.device)
    device_name = encoder.device
    if encoder.device.startswith("cuda"):
        import torch

        device_name = torch.cuda.get_device_name(0)

    photos, versions = read_manifests(args.specs, work, limit=args.limit)
    vectors, kept, throughput = embed_photos(encoder, photos, args.batch_size, args.workers, args.image_access)
    if not kept:
        raise SystemExit("no photo could be embedded")
    photos = [photos[i] for i in kept]
    log.info("embedded %d photos in %.0fs: %.1f images/s (encoder alone %.1f/s)", throughput["embedded"],
             throughput["seconds_total"], throughput["images_per_second"], throughput["encoder_images_per_second"],
             extra={"event": "throughput", **{k: v for k, v in throughput.items() if k != "failed_examples"}})

    items = [{"id": i, "image_id": p["image_id"], "source": p["source"],
              "image_url": storage.public_url(p["image"]), "caption": p["captions"][0] if p["captions"] else ""}
             for i, p in enumerate(photos)]
    index = SearchIndex.build(vectors, items, m=args.hnsw_m, ef_construction=args.ef_construction,
                              ef_search=args.ef_search)

    # Queries for the index checks: captions of random photos, encoded once.
    rng = np.random.default_rng(215)
    sample = rng.choice(len(photos), size=min(args.recall_queries, len(photos)), replace=False)
    probe_texts = [photos[i]["captions"][0] if photos[i]["captions"] else "a photo" for i in sample]
    probe = encoder.encode_texts(probe_texts)
    index_stats = dict(index.params)
    index_stats["recall@10_vs_exact"] = round(recall_at_k_vs_exact(index, vectors, probe, k=10), 4)
    index_stats["query_latency_ms"] = query_latency_ms(index, probe[:500], k=10)
    log.info("HNSW: recall@10 vs exact %.4f, p50 %.3f ms", index_stats["recall@10_vs_exact"],
             index_stats["query_latency_ms"]["p50"], extra={"event": "index"})

    retrieval = evaluate_retrieval(encoder, photos, vectors, args.eval_list)

    out_dir = work / "bundle"
    index.save(out_dir)
    save_text_tower(encoder, out_dir / "text_encoder.pt")
    # The bundle must answer queries exactly like the full model: reload and compare.
    reloaded = load_encoder(args.model, out_dir / "text_encoder.pt", device=encoder.device, text_only=True)
    drift = float(np.abs(reloaded.encode_texts(probe_texts[:32]) - probe[:32]).max())
    if drift > 1e-3:
        raise SystemExit(f"text encoder in the bundle differs from the checkpoint (max diff {drift})")
    del reloaded
    if not args.no_embeddings:
        np.save(out_dir / "embeddings.npy", vectors.astype(np.float32))

    counts = Counter(p["source"] for p in photos)
    bundle = {
        "name": Path(args.out.rstrip("/")).name,
        "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": {"name": args.model, "arch": encoder.arch, "checkpoint": args.checkpoint,
                  "checkpoint_sha256": ckpt_sha, "dim": int(vectors.shape[1])},
        "photos": len(photos), "photos_per_source": dict(counts), "data": versions,
        "index": {"file": "index.faiss", "items": "items.jsonl", **index.params},
        "text_encoder": "text_encoder.pt",
        "stats": {"device": device_name, "throughput": throughput, "index": index_stats, "retrieval": retrieval,
                  "seconds_total": round(time.perf_counter() - t0, 1)},
        "provenance": {"git_sha": os.environ.get("GLIMPSE_GIT_SHA", ""), "image": os.environ.get("GLIMPSE_IMAGE", ""),
                       "python": platform.python_version(), "args": {k: v for k, v in vars(args).items()
                                                                    if k not in {"specs", "eval_list"}}},
    }
    (out_dir / "bundle.json").write_text(json.dumps(bundle, indent=2))
    for f in sorted(out_dir.iterdir()):
        storage.put(f, storage.join(args.out, f.name))
    log.info("bundle written to %s", args.out, extra={"event": "done", "out": args.out})
    return bundle


def main(argv=None) -> int:
    logs.setup()
    args = parse_args(argv)
    with tempfile.TemporaryDirectory(prefix="glimpse-index-") as tmp:
        bundle = build(args, Path(tmp))
    print(json.dumps(bundle["stats"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
