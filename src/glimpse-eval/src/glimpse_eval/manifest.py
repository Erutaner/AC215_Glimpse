"""Evaluation-set format.

An evaluation set is a JSONL file with one line per image:

    {"image_id": "391895",
     "image": "val2017/000000391895.jpg",
     "captions": ["A man riding a bike ...", "..."],
     "caption_meta": [{"mentions_text": false}, ...]}

`image` may be absolute, relative to the manifest's folder (or to an explicit
image root), or a URL such as gs://bucket/path.jpg. `caption_meta` is optional;
when present it has one dict per caption and drives slice analysis.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class EvalSet:
    name: str
    image_ids: list[str]
    image_paths: list[str]
    captions: list[str]
    caption_image: np.ndarray  # caption index -> image index
    caption_meta: list[dict] = field(default_factory=list)
    fingerprint: str = ""

    @property
    def n_images(self) -> int:
        return len(self.image_paths)

    @property
    def n_captions(self) -> int:
        return len(self.captions)


def _is_url(path: str) -> bool:
    return "://" in path


def fingerprint(path: str | Path) -> str:
    """Identify the exact data version of a manifest.

    If DVC tracks the file (a sibling `<file>.dvc` exists), use the md5 that DVC
    recorded, so results point at a DVC version. Otherwise hash the file.
    """
    path = Path(path)
    dvc_file = path.with_name(path.name + ".dvc")
    if dvc_file.exists():
        match = re.search(r"md5:\s*([0-9a-f]{32})", dvc_file.read_text())
        if match:
            return f"dvc:{match.group(1)}"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return f"sha256:{digest[:32]}"


def load_manifest(
    path: str | Path,
    image_root: str | Path | None = None,
    limit: int | None = None,
    name: str | None = None,
) -> EvalSet:
    path = Path(path)
    root = str(image_root) if image_root is not None else str(path.parent)
    image_ids, image_paths, captions, caption_image, caption_meta = [], [], [], [], []
    with path.open() as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            caps = rec.get("captions") or []
            if not caps:
                raise ValueError(f"{path}:{line_no}: image has no captions")
            metas = rec.get("caption_meta") or [{} for _ in caps]
            if len(metas) != len(caps):
                raise ValueError(f"{path}:{line_no}: caption_meta length != captions length")
            img = str(rec["image"])
            if not (_is_url(img) or Path(img).is_absolute()):
                img = root.rstrip("/") + "/" + img if _is_url(root) else str(Path(root) / img)
            idx = len(image_paths)
            image_ids.append(str(rec.get("image_id", idx)))
            image_paths.append(img)
            for cap, meta in zip(caps, metas):
                captions.append(str(cap))
                caption_image.append(idx)
                caption_meta.append(dict(meta))
            if limit is not None and len(image_paths) >= limit:
                break
    fp = fingerprint(path)
    if limit is not None:
        fp += f":first{limit}"
    return EvalSet(
        name=name or path.stem,
        image_ids=image_ids,
        image_paths=image_paths,
        captions=captions,
        caption_image=np.asarray(caption_image, dtype=np.int64),
        caption_meta=caption_meta,
        fingerprint=fp,
    )


def write_manifest(records: list[dict], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return path
