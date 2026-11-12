"""Near-duplicate audit of a fine-tuning split with glimpse-eval's leakage check.

    python scripts/audit_split.py --train train.jsonl \
        --eval textcaps_dev=development.jsonl coco_karpathy5k_test=coco_karpathy5k_test.jsonl \
        --out audit.json

`glimpse-eval leakage` hashes the training images again for every evaluation
set. This wrapper calls the same `find_leaks` once on all evaluation images,
so each image is read once, then reports the result per evaluation set.

An image counts as leaked when a training image has the same bytes (SHA-256)
or a 64-bit difference hash within `--max-distance` bits. The difference hash
also matches unrelated images that are almost uniform, so near duplicates are
candidates to look at, not confirmed copies.
"""

from __future__ import annotations

import argparse
import json
import sys
import time

from glimpse_eval.leakage import find_leaks
from glimpse_eval.manifest import load_manifest


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--train", required=True)
    p.add_argument("--eval", required=True, nargs="+", help="name=manifest pairs")
    p.add_argument("--max-distance", type=int, default=4)
    p.add_argument("--workers", type=int, default=24)
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)

    started = time.time()
    train = load_manifest(args.train)
    owner: dict[str, str] = {}
    sizes: dict[str, int] = {}
    eval_paths: list[str] = []
    for item in args.eval:
        name, _, path = item.partition("=")
        ds = load_manifest(path)
        sizes[name] = ds.n_images
        for image in ds.image_paths:
            owner[image] = name
            eval_paths.append(image)

    found = find_leaks(train.image_paths, eval_paths, max_distance=args.max_distance, workers=args.workers)
    report = {"train": args.train, "n_train": train.n_images, "max_distance": args.max_distance,
              "train_fingerprint": train.fingerprint, "seconds": None, "sets": {}}
    for name, n in sizes.items():
        exact = [e for e in found["exact"] if owner[e["eval"]] == name]
        near = [e for e in found["near"] if owner[e["eval"]] == name]
        leaked = sorted({e["eval"] for e in exact} | {e["eval"] for e in near})
        by_distance: dict[str, int] = {}
        for e in near:
            by_distance[str(e["distance"])] = by_distance.get(str(e["distance"]), 0) + 1
        report["sets"][name] = {
            "n_eval": n, "exact_pairs": len(exact), "near_pairs": len(near),
            "near_pairs_by_distance": dict(sorted(by_distance.items())),
            "eval_images_affected": len(leaked), "share_affected": round(len(leaked) / n, 5),
            "exact": exact, "near": near, "leaked_eval_images": leaked,
        }
        print(f"{name}: {len(exact)} exact, {len(near)} near-duplicate pairs "
              f"({len(leaked)} of {n} evaluation images affected)", flush=True)
    report["seconds"] = round(time.time() - started, 1)
    with open(args.out, "w") as f:
        json.dump(report, f, indent=2)
    print(f"wrote {args.out} in {report['seconds']} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
