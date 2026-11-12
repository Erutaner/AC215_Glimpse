"""Build the training pack: every image of a manifest, resized, in one tar.

    python -m app.pack --manifest textcaps_train.jsonl --images-dir train_images \
        --out textcaps_train_336.tar

The candidate models read 224 px inputs. A short side of 336 px keeps enough
detail for random crops and makes the pack about a tenth of the originals, so
a training job downloads it in seconds and decodes images several times
faster. Images already smaller than the target are stored unchanged.

A sidecar `<out>.json` records how the pack was made and its SHA-256; the
training run logs that hash.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import tarfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from . import storage
from .data import image_name, load_records


def _resize(args: tuple[str, int, int]) -> tuple[str, bytes]:
    from PIL import Image

    path, short_side, quality = args
    with Image.open(path) as img:
        img = img.convert("RGB")
        w, h = img.size
        scale = short_side / min(w, h)
        if scale < 1:
            img = img.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=quality, optimize=True)
    return Path(path).name, buf.getvalue()


def build(manifest: str, images_dir: str, out: str, short_side: int = 336, quality: int = 92,
          workers: int = 4, limit: int = 0) -> dict:
    records = load_records(manifest, limit=limit)
    names = sorted({image_name(r) for r in records})
    jobs = [(str(Path(images_dir) / n), short_side, quality) for n in names]
    out_path = Path(out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.time()
    total = 0
    with tarfile.open(out_path, "w") as tar, ProcessPoolExecutor(workers) as pool:
        for i, (name, data) in enumerate(pool.map(_resize, jobs, chunksize=64), 1):
            info = tarfile.TarInfo(name)
            info.size = len(data)
            info.mtime = 0  # fixed timestamp: the same inputs give the same tar
            tar.addfile(info, io.BytesIO(data))
            total += len(data)
            if i % 2000 == 0:
                print(f"  {i}/{len(jobs)} images", flush=True)
    meta = {
        "pack": out_path.name,
        "images": len(names),
        "short_side": short_side,
        "jpeg_quality": quality,
        "bytes": out_path.stat().st_size,
        "sha256": storage.sha256_file(out_path),
        "manifest": Path(manifest).name,
        "manifest_sha256": storage.sha256_file(manifest) if not storage.is_remote(manifest) else None,
        "seconds": round(time.time() - started, 1),
    }
    Path(str(out_path) + ".json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m app.pack", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--manifest", required=True)
    p.add_argument("--images-dir", required=True, help="local folder with the original images")
    p.add_argument("--out", required=True, help="tar file to write")
    p.add_argument("--short-side", type=int, default=336)
    p.add_argument("--quality", type=int, default=92)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--limit", type=int, default=0)
    args = p.parse_args(argv)
    meta = build(args.manifest, args.images_dir, args.out, args.short_side, args.quality,
                 args.workers, args.limit)
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
