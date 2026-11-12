"""Does the result change when the near-duplicate candidates are left out?

    python scripts/exclude_candidates.py --run ms3-siglip-b16-r16 --audit audit.json

For each evaluation set this recomputes text-to-image Recall@K of the
pretrained and the fine-tuned model twice: over all captions, and over the
captions whose image is not a near-duplicate candidate of a training image
(as listed by scripts/audit_split.py). The gallery is unchanged; only the
queries of the flagged images are dropped. If the two rows agree, the
candidates do not explain the gain.

Reads the rank files the final evaluation wrote (`eval/*.npz`) and the
manifests, from the bucket or from local paths.
"""

from __future__ import annotations

import argparse
import io
import json
import sys

import fsspec
import numpy as np

BUCKET = "gs://glimpse-512102-data"
SETS = {
    "textcaps_dev": f"{BUCKET}/datasets/textcaps/splits/ms3_seed42_58e3cac9/gcs/development.jsonl",
    "coco_karpathy5k_test": f"{BUCKET}/datasets/manifests/coco_karpathy5k_test.jsonl",
}


def read(path: str) -> bytes:
    with fsspec.open(path, "rb") as f:
        return f.read()


def recalls(ranks: np.ndarray, ks=(1, 5, 10)) -> dict[str, float]:
    return {f"R@{k}": float((ranks <= k).mean()) for k in ks}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True)
    p.add_argument("--audit", required=True, help="JSON written by audit_split.py (local path or gs://)")
    p.add_argument("--runs-dir", default=f"{BUCKET}/runs")
    p.add_argument("--out", help="write the numbers as JSON")
    args = p.parse_args(argv)

    audit = json.loads(read(args.audit))
    summary = json.loads(read(f"{args.runs_dir}/{args.run}/summary.json"))
    base = summary["config"]["model"].replace("/", "_").replace(":", "_")
    report = {}
    for name, manifest in SETS.items():
        images = [json.loads(line)["image"] for line in read(manifest).decode("utf-8").splitlines() if line.strip()]
        flagged = set(audit["sets"][name]["leaked_eval_images"])
        flagged_index = np.array([i for i, image in enumerate(images) if image in flagged], dtype=np.int64)
        rows = {}
        for label, stem in (("pretrained", base), ("fine-tuned", args.run)):
            npz = np.load(io.BytesIO(read(f"{args.runs_dir}/{args.run}/eval/{stem}__{name}.npz")))
            ranks, owner = npz["t2i"], npz["caption_image"]
            keep = ~np.isin(owner, flagged_index)
            rows[label] = {"all": recalls(ranks), "without_candidates": recalls(ranks[keep]),
                           "captions": int(len(ranks)), "captions_kept": int(keep.sum())}
        report[name] = {"flagged_images": len(flagged_index), "images": len(images), **rows}
        print(f"\n{name}: {len(flagged_index)} of {len(images)} images flagged, "
              f"{rows['pretrained']['captions'] - rows['pretrained']['captions_kept']} captions dropped")
        print(f"{'':28s}{'R@1':>8s}{'R@5':>8s}{'R@10':>8s}")
        for scope in ("all", "without_candidates"):
            for label in ("pretrained", "fine-tuned"):
                r = rows[label][scope]
                print(f"{label + ', ' + scope.replace('_', ' '):28s}" + "".join(f"{100 * r[k]:8.2f}" for k in r))
            gain = {k: rows["fine-tuned"][scope][k] - rows["pretrained"][scope][k] for k in rows["pretrained"][scope]}
            print(f"{'gain, ' + scope.replace('_', ' '):28s}" + "".join(f"{100 * v:+8.2f}" for v in gain.values()))
    if args.out:
        with open(args.out, "w") as f:
            json.dump(report, f, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
