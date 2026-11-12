"""Paired test between two fine-tuned runs, with glimpse-eval's `compare`.

    python scripts/compare_runs.py ms3-siglip-b16-r64 ms3-siglip-b16-r16

The final evaluation of each run already compares it with its own pretrained
model. This compares two finished runs with each other on every evaluation
set both were scored on, which is what model selection needs: is A better
than B by more than the choice of test images can explain?

Downloads the two runs' result files from the bucket and calls
`glimpse_eval.cli.compare`, so the test is the same paired cluster bootstrap.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import fsspec
from glimpse_eval import cli as ge

RUNS = "gs://glimpse-512102-data/runs"


def fetch(run: str, name: str, folder: Path, runs_dir: str) -> Path | None:
    out = folder / run
    out.mkdir(parents=True, exist_ok=True)
    for suffix in (".json", ".npz"):
        src = f"{runs_dir}/{run}/eval/{run}__{name}{suffix}"
        try:
            with fsspec.open(src, "rb") as f:
                (out / f"{run}__{name}{suffix}").write_bytes(f.read())
        except FileNotFoundError:
            return None
    return out / f"{run}__{name}.json"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("--sets", nargs="+", default=["textcaps_dev", "coco_karpathy5k_test"])
    p.add_argument("--runs-dir", default=RUNS)
    p.add_argument("--out", help="write the reports as JSON")
    args = p.parse_args(argv)
    reports = {}
    with tempfile.TemporaryDirectory() as tmp:
        for name in args.sets:
            a = fetch(args.a, name, Path(tmp), args.runs_dir)
            b = fetch(args.b, name, Path(tmp), args.runs_dir)
            if a is None or b is None:
                print(f"{name}: one of the runs has no result, skipped")
                continue
            report = ge.compare(str(a), str(b))
            ge.print_compare(report)
            reports[name] = report
    if args.out:
        Path(args.out).write_text(json.dumps(reports, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
