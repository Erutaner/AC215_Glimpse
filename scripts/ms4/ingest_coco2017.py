"""Bring one COCO 2017 image archive into the team bucket as resized copies plus a manifest.

    python ingest_coco2017.py --split val2017 --work /data/ms4 \
        --exclude gs://glimpse-512102-data/datasets/manifests/coco_karpathy5k_test.jsonl

Runs on a cloud machine; nothing is downloaded to a laptop. For one split it

1. downloads http://images.cocodataset.org/zips/<split>.zip (resumable),
2. reads every JPEG straight from the archive (no extraction), shrinks it so the
   short side is at most --short-side pixels and writes a JPEG copy,
3. uploads the copies to  <bucket>/datasets/coco2017/s<short-side>/<split>/<id>.jpg,
4. writes a manifest in the team's evaluation format (one JSON line per image:
   image_id, image, captions) to <bucket>/datasets/manifests/ms4/coco2017_<split>.jsonl,
5. writes a report with counts, sizes and timings next to the manifest.

Images whose COCO id is in an --exclude manifest are skipped: the 5,000 COCO
Karpathy test photos are already in the collection (they come from the same
2014 pool as train2017 and val2017), and every photo must appear once.
Captions are attached where COCO publishes them (train2017, val2017).

Needs: Python 3.10+, Pillow, curl and gcloud on the PATH.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import subprocess
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ZIP_URL = "http://images.cocodataset.org/zips/{split}.zip"
ANN_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
BUCKET = "gs://glimpse-512102-data"

_ZIP: zipfile.ZipFile | None = None


def run(cmd: list[str]) -> None:
    subprocess.run(cmd, check=True)


def coco_id(name: str) -> int:
    """'train2017/000000000009.jpg' or 'COCO_val2014_000000000042.jpg' -> 9, 42."""
    return int(Path(name).stem.split("_")[-1])


def excluded_ids(uris: list[str], work: Path) -> set[int]:
    ids: set[int] = set()
    for n, uri in enumerate(uris):
        local = work / f"exclude_{n}.jsonl"
        run(["gcloud", "storage", "cp", uri, str(local)])
        for line in local.read_text(encoding="utf-8").splitlines():
            if line.strip():
                ids.add(coco_id(json.loads(line)["image"]))
    return ids


def captions_for(split: str, work: Path) -> dict[int, list[str]]:
    """COCO captions per image id; empty for the splits COCO publishes without captions."""
    if split not in {"train2017", "val2017"}:
        return {}
    archive = work / "annotations_trainval2017.zip"
    if not archive.exists():
        run(["curl", "-sSL", "--retry", "5", "-C", "-", "-o", str(archive), ANN_URL])
    with zipfile.ZipFile(archive) as z:
        data = json.loads(z.read(f"annotations/captions_{split}.json"))
    out: dict[int, list[str]] = {}
    for a in sorted(data["annotations"], key=lambda a: a["id"]):
        out.setdefault(int(a["image_id"]), []).append(" ".join(a["caption"].split()))
    return out


def _open(zip_path: str) -> None:
    global _ZIP
    _ZIP = zipfile.ZipFile(zip_path)


def _shrink(job: tuple[str, str, int, int]) -> dict:
    """Read one member, write the resized copy; returns facts for the report."""
    from PIL import Image

    member, out_path, short_side, quality = job
    raw = _ZIP.read(member)
    try:
        with Image.open(io.BytesIO(raw)) as img:
            width, height = img.size
            scale = short_side / min(width, height)
            if scale < 1:
                target = (max(1, round(width * scale)), max(1, round(height * scale)))
                img.draft("RGB", target)          # let the JPEG decoder do part of the reduction
                img = img.convert("RGB").resize(target, Image.LANCZOS)
            else:
                img = img.convert("RGB")
            buf = io.BytesIO()
            img.save(buf, "JPEG", quality=quality, optimize=True)
    except Exception as exc:  # a broken file must not stop 100,000 others
        return {"member": member, "error": f"{type(exc).__name__}: {exc}"}
    data = buf.getvalue()
    Path(out_path).write_bytes(data)
    return {"member": member, "bytes_in": len(raw), "bytes_out": len(data), "width": width, "height": height,
            "sha256": hashlib.sha256(data).hexdigest()}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", required=True, choices=["train2017", "val2017", "test2017", "unlabeled2017"])
    p.add_argument("--work", required=True, help="scratch folder on a disk with room for the archive")
    p.add_argument("--bucket", default=BUCKET)
    p.add_argument("--short-side", type=int, default=384)
    p.add_argument("--quality", type=int, default=90)
    p.add_argument("--exclude", action="append", default=[], help="manifest whose COCO ids are skipped; repeatable")
    p.add_argument("--limit", type=int, default=0, help="first N images only (pilot runs)")
    p.add_argument("--processes", type=int, default=os.cpu_count() or 4)
    p.add_argument("--chunk", type=int, default=20000, help="images resized and uploaded per round")
    p.add_argument("--keep-archive", action="store_true")
    args = p.parse_args()

    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    report: dict = {"split": args.split, "short_side": args.short_side, "quality": args.quality,
                    "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}

    t = time.time()
    archive = work / f"{args.split}.zip"
    run(["curl", "-sSL", "--retry", "5", "-C", "-", "-o", str(archive), ZIP_URL.format(split=args.split)])
    report["download"] = {"bytes": archive.stat().st_size, "seconds": round(time.time() - t, 1)}
    print(f"downloaded {archive.stat().st_size / 1e9:.2f} GB in {report['download']['seconds']} s", flush=True)

    skip = excluded_ids(args.exclude, work)
    captions = captions_for(args.split, work)
    with zipfile.ZipFile(archive) as z:
        members = sorted(n for n in z.namelist() if n.lower().endswith(".jpg"))
    in_archive = len(members)
    members = [m for m in members if coco_id(m) not in skip]
    report["images_in_archive"], report["skipped_already_in_collection"] = in_archive, in_archive - len(members)
    if args.limit:
        members = members[:args.limit]

    # Resize and upload in chunks, deleting each chunk after its upload, so the
    # scratch disk only ever holds the archive plus one chunk of copies.
    out_dir = work / "out" / args.split
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"{args.bucket}/datasets/coco2017/s{args.short_side}/{args.split}"
    jobs = [(m, str(out_dir / f"{coco_id(m):012d}.jpg"), args.short_side, args.quality) for m in members]
    done: list[dict] = []
    resize_seconds = upload_seconds = 0.0
    with ProcessPoolExecutor(args.processes, initializer=_open, initargs=(str(archive),)) as pool:
        for start in range(0, len(jobs), args.chunk):
            t = time.time()
            facts = list(pool.map(_shrink, jobs[start:start + args.chunk], chunksize=64))
            resize_seconds += time.time() - t
            done += facts
            t = time.time()
            run(["gcloud", "storage", "cp", "--recursive", "--no-clobber", "--quiet", "--no-user-output-enabled",
                 str(out_dir) + "/*", prefix + "/"])
            upload_seconds += time.time() - t
            for path in out_dir.iterdir():
                path.unlink()
            print(f"{args.split}: {len(done)}/{len(jobs)} resized and uploaded "
                  f"(resize {len(done) / max(resize_seconds, 1e-9):.0f}/s, "
                  f"upload {len(done) / max(upload_seconds, 1e-9):.0f}/s)", flush=True)
    good = [f for f in done if "error" not in f]
    bad = [f for f in done if "error" in f]
    report["resize"] = {"images": len(good), "failed": len(bad), "failed_examples": bad[:10],
                        "seconds": round(resize_seconds, 1),
                        "images_per_second": round(len(good) / max(resize_seconds, 1e-9), 1),
                        "bytes_in": sum(f["bytes_in"] for f in good), "bytes_out": sum(f["bytes_out"] for f in good)}
    report["upload"] = {"prefix": prefix, "seconds": round(upload_seconds, 1),
                        "images_per_second": round(len(good) / max(upload_seconds, 1e-9), 1)}

    manifest = work / f"coco2017_{args.split}.jsonl"
    with manifest.open("w", encoding="utf-8", newline="\n") as f:
        for fact in sorted(good, key=lambda x: coco_id(x["member"])):
            iid = coco_id(fact["member"])
            f.write(json.dumps({"image_id": str(iid), "image": f"{prefix}/{iid:012d}.jpg",
                                "captions": captions.get(iid, []), "width": fact["width"], "height": fact["height"],
                                "sha256": fact["sha256"]}, ensure_ascii=False) + "\n")
    report["manifest"] = {"uri": f"{args.bucket}/datasets/manifests/ms4/{manifest.name}", "images": len(good),
                          "with_captions": sum(1 for x in good if captions.get(coco_id(x["member"]))),
                          "sha256": hashlib.sha256(manifest.read_bytes()).hexdigest()}
    report["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    report_path = work / f"coco2017_{args.split}.report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    suffix = f".limit{args.limit}" if args.limit else ""
    run(["gcloud", "storage", "cp", str(manifest), report["manifest"]["uri"] + suffix])
    run(["gcloud", "storage", "cp", str(report_path),
         f"{args.bucket}/datasets/manifests/ms4/{report_path.name}{suffix}"])

    if not args.keep_archive:
        archive.unlink()
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
