"""Training data: manifests, the dev split, the image pack and the dataset.

The manifest is the glimpse-eval JSONL format, one line per image:
    {"image_id": ..., "image": ".../<name>.jpg", "captions": [five strings]}

Images are read from a pack, a tar of the training images resized to a short
side of 336 px (see pack.py). The job downloads and extracts it once to local
disk, which is far faster than fetching 22,000 objects from the bucket every
epoch. Inside the pack an image is stored under its file name.

Everything that picks data is a pure function of (seed, epoch, image id):
which images are held out, the order of the batches, which caption is used
and where each image is cropped. A run therefore sees the same inputs every
time, and a job restarted after a preemption continues with the batches it
would have seen.

Images are decoded in a thread pool, not in worker processes. Pillow releases
the GIL while it decodes and resizes, so threads scale well, and nothing has
to pass through /dev/shm, which is small in managed training containers.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import random
import tarfile
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import storage

log = logging.getLogger("glimpse.finetune.data")


def _hash(*parts) -> int:
    text = "\x1f".join(str(p) for p in parts)
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big")


def load_records(manifest: str, limit: int = 0) -> list[dict]:
    """Read a manifest (local or gs://). Keeps only what training needs."""
    records = []
    for line_no, line in enumerate(storage.read_text(manifest).splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        captions = [c.strip() for c in rec.get("captions") or [] if c and c.strip()]
        if not captions:
            raise ValueError(f"{manifest}:{line_no}: image has no captions")
        records.append({"image_id": str(rec.get("image_id", line_no)),
                        "image": str(rec["image"]), "captions": captions})
    ids = [r["image_id"] for r in records]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{manifest}: duplicate image_id values")
    if limit:
        records = records[:limit]
    return records


def split_dev(records: list[dict], dev_images: int, seed: int) -> tuple[list[dict], list[dict]]:
    """Hold out `dev_images` images, chosen by a hash of (seed, image id).

    The choice does not depend on the order of the manifest, and adding or
    removing other images does not move an image between the two sides.
    """
    if dev_images <= 0:
        return list(records), []
    if dev_images >= len(records):
        raise ValueError(f"dev_images={dev_images} leaves no training data ({len(records)} images)")
    ranked = sorted(records, key=lambda r: (_hash(seed, "dev", r["image_id"]), r["image_id"]))
    dev_ids = {r["image_id"] for r in ranked[:dev_images]}
    train = [r for r in records if r["image_id"] not in dev_ids]
    dev = [r for r in records if r["image_id"] in dev_ids]
    return train, dev


def image_name(record: dict) -> str:
    return record["image"].replace("\\", "/").rsplit("/", 1)[-1]


def fetch_pack(pack: str, cache_dir: str | Path) -> Path:
    """Download (if remote) and extract a pack once; return the image folder."""
    cache = Path(cache_dir)
    name = pack.rstrip("/").rsplit("/", 1)[-1]
    target = cache / (name + ".d")
    marker = target / ".complete"
    if marker.exists():
        return target
    local = Path(pack)
    if storage.is_remote(pack):
        local = cache / name
        log.info("downloading %s", pack)
        storage.download(pack, local)
    target.mkdir(parents=True, exist_ok=True)
    log.info("extracting %s", local)
    with tarfile.open(local) as tar:
        tar.extractall(target, filter="data")
    marker.write_text(storage.sha256_file(local))
    if storage.is_remote(pack):
        local.unlink()
    return target


def caption_index(seed: int, epoch: int, image_id: str, n_captions: int) -> int:
    """Which of an image's captions is used in a given epoch."""
    return _hash(seed, "caption", epoch, image_id) % n_captions


def epoch_batches(n: int, batch_size: int, seed: int, epoch: int, start_batch: int = 0) -> list[list[int]]:
    """The batches of one epoch: a seeded shuffle, incomplete last batch dropped.

    `start_batch` skips batches that were already trained before a restart.
    """
    order = sorted(range(n), key=lambda i: _hash(seed, "order", epoch, i))
    batches = [order[s:s + batch_size] for s in range(0, n - batch_size + 1, batch_size)]
    return batches[start_batch:]


class CaptionImages:
    """Map-style dataset: (image tensor, caption string) for one epoch."""

    def __init__(self, records: list[dict], image_dir: str | Path, transform, seed: int, epoch: int = 0):
        self.records = records
        self.image_dir = Path(image_dir)
        self.transform = transform
        self.seed = seed
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.records)

    def caption(self, index: int) -> str:
        rec = self.records[index]
        return rec["captions"][caption_index(self.seed, self.epoch, rec["image_id"], len(rec["captions"]))]

    def __getitem__(self, index: int):
        from PIL import Image

        rec = self.records[index]
        with Image.open(self.image_dir / image_name(rec)) as img:
            img = img.convert("RGB")
            if getattr(self.transform, "seeded", False):
                rng = random.Random(_hash(self.seed, "crop", self.epoch, rec["image_id"]))
                image = self.transform(img, rng)
            else:
                image = self.transform(img)
        return image, self.caption(index)


class Images:
    """Images only, in manifest order (for encoding the dev set)."""

    def __init__(self, records: list[dict], image_dir: str | Path, transform):
        self.records = records
        self.image_dir = Path(image_dir)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int):
        from PIL import Image

        with Image.open(self.image_dir / image_name(self.records[index])) as img:
            return self.transform(img.convert("RGB"))


def flatten_captions(records: list[dict]) -> tuple[list[str], list[int]]:
    """All captions of a record list and, for each, the index of its image."""
    captions, owner = [], []
    for i, rec in enumerate(records):
        captions.extend(rec["captions"])
        owner.extend([i] * len(rec["captions"]))
    return captions, owner


def check_images(records: list[dict], image_dir: str | Path) -> None:
    missing = [image_name(r) for r in records if not (Path(image_dir) / image_name(r)).exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} of {len(records)} images are not in {image_dir}, e.g. {missing[:3]}")


class SeededCrop:
    """Training transform: a random-resized crop whose randomness comes from
    the RNG passed in, then the model's own normalisation.

    The crop keeps at least `scale[0]` of the image area, so text near the
    edges is rarely cut off, and there is no horizontal flip: mirrored text
    would no longer match its caption.
    """

    seeded = True

    def __init__(self, size: int, mean, std, scale=(0.8, 1.0), ratio=(3 / 4, 4 / 3)):
        self.size = int(size)
        self.mean = tuple(float(m) for m in mean)
        self.std = tuple(float(s) for s in std)
        self.scale = tuple(scale)
        self.ratio = tuple(ratio)

    def box(self, width: int, height: int, rng: random.Random) -> tuple[int, int, int, int]:
        area = width * height
        for _ in range(10):
            target = area * rng.uniform(*self.scale)
            aspect = math.exp(rng.uniform(math.log(self.ratio[0]), math.log(self.ratio[1])))
            w, h = round(math.sqrt(target * aspect)), round(math.sqrt(target / aspect))
            if 0 < w <= width and 0 < h <= height:
                left, top = rng.randint(0, width - w), rng.randint(0, height - h)
                return left, top, left + w, top + h
        side = min(width, height)                # fallback: centre square
        left, top = (width - side) // 2, (height - side) // 2
        return left, top, left + side, top + side

    def __call__(self, image, rng: random.Random):
        import numpy as np
        import torch
        from PIL import Image

        crop = image.resize((self.size, self.size), Image.BICUBIC, box=self.box(*image.size, rng))
        x = torch.from_numpy(np.asarray(crop, dtype=np.float32) / 255.0).permute(2, 0, 1)
        mean = torch.tensor(self.mean).view(3, 1, 1)
        std = torch.tensor(self.std).view(3, 1, 1)
        return (x - mean) / std


def sequential_batches(n: int, batch_size: int) -> list[list[int]]:
    return [list(range(s, min(s + batch_size, n))) for s in range(0, n, batch_size)]


class ThreadLoader:
    """Yield batches of a map-style dataset, loading items in a thread pool.

    Batches come out in the order given. `prefetch` batches are loaded ahead
    of the consumer. With workers=0 everything runs in the calling thread.
    """

    def __init__(self, dataset, batches: list[list[int]], workers: int = 4, prefetch: int = 3):
        self.dataset = dataset
        self.batches = batches
        self.workers = workers
        self.prefetch = max(1, prefetch)

    def __len__(self) -> int:
        return len(self.batches)

    @staticmethod
    def _collate(items):
        import torch

        if isinstance(items[0], tuple):
            return torch.stack([item[0] for item in items]), [item[1] for item in items]
        return torch.stack(items)

    def __iter__(self):
        if self.workers <= 0:
            for batch in self.batches:
                yield self._collate([self.dataset[i] for i in batch])
            return
        with ThreadPoolExecutor(self.workers) as pool:
            queue: deque = deque()
            pending = iter(self.batches)

            def schedule() -> None:
                batch = next(pending, None)
                if batch is not None:
                    queue.append([pool.submit(self.dataset.__getitem__, i) for i in batch])

            for _ in range(self.prefetch):
                schedule()
            while queue:
                futures = queue.popleft()
                schedule()
                yield self._collate([f.result() for f in futures])
