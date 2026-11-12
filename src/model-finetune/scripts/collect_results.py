"""Collect the before/after numbers of finished runs into one table.

    python scripts/collect_results.py ms3-siglip-b16-r16 ms3-clip-b32-r16 --out results.md

Reads, for each run, `summary.json` and the paired tests that the final
evaluation wrote to `<runs>/<run>/eval/compare__<run>__<set>.json`, straight
from the public bucket (no credentials needed), and prints Markdown tables:
text-to-image Recall@K and MRR before and after fine-tuning, the difference
with its 95% paired-bootstrap interval, and the same difference for captions
that do and do not mention text in the image.

Only the standard library is used, so the script runs anywhere.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request

RUNS = "https://storage.googleapis.com/glimpse-512102-data/runs"
METRICS = ("R@1", "R@5", "R@10", "MRR")


def fetch(url: str):
    try:
        with urllib.request.urlopen(url, timeout=60) as r:
            return json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        if e.code in (403, 404):
            return None
        raise


def test_of(report: dict, scope: str, direction: str, metric: str) -> dict | None:
    for t in report["tests"]:
        if (t["scope"], t["direction"], t["metric"]) == (scope, direction, metric):
            return t
    return None


def pair(t: dict) -> str:
    return f"{100 * t['b']:.2f} -> {100 * t['a']:.2f}"


def delta(t: dict) -> str:
    lo, hi = t["ci"]
    return f"{100 * t['diff']:+.2f} [{100 * lo:+.2f}, {100 * hi:+.2f}]"


def collect(runs: list[str], sets: list[str], base: str = RUNS) -> dict:
    out = {}
    for run in runs:
        summary = fetch(f"{base}/{run}/summary.json")
        if summary is None:
            print(f"warning: {run} has no summary.json yet", file=sys.stderr)
            continue
        reports = {s: fetch(f"{base}/{run}/eval/compare__{run}__{s}.json") for s in sets}
        out[run] = {"summary": summary, "reports": reports}
    return out


def render(data: dict, sets: list[str]) -> str:
    lines = []
    for s in sets:
        lines += [f"**Text-to-image retrieval on `{s}`, pretrained -> fine-tuned (%)**", "",
                  "| Run | Model | Recall@1 | Recall@5 | Recall@5 change [95% CI] | Recall@10 | MRR |",
                  "|---|---|---|---|---|---|---|"]
        for run, d in data.items():
            rep = d["reports"].get(s)
            if rep is None:
                continue
            t = {m: test_of(rep, "all", "t2i", m) for m in METRICS}
            lines.append(f"| `{run}` | {d['summary']['config']['model']} | {pair(t['R@1'])} | {pair(t['R@5'])} | "
                         f"{delta(t['R@5'])} | {pair(t['R@10'])} | {pair(t['MRR'])} |")
        lines.append("")
    slices = []
    for run, d in data.items():
        for s in sets:
            rep = d["reports"].get(s)
            if rep is None:
                continue
            scopes = sorted({t["scope"] for t in rep["tests"]} - {"all"})
            if len(scopes) < 2:
                continue
            cells = []
            for scope in scopes:
                t = test_of(rep, scope, "t2i", "R@5")
                cells.append(f"{pair(t)} ({delta(t)})")
            slices.append(f"| `{run}` | `{s}` | " + " | ".join(cells) + " |")
            header = scopes
    if slices:
        lines += ["**Recall@5 by whether the caption mentions text in the image**", "",
                  "| Run | Set | " + " | ".join(header) + " |", "|---|---|" + "---|" * len(header), *slices, ""]
    lines += ["**Training**", "",
              "| Run | Model | Trainable parameters | Batch | Epochs (best) | GPU | Training time | Restarts |",
              "|---|---|---|---|---|---|---|---|"]
    for run, d in data.items():
        s = d["summary"]
        c = s["config"]
        best = (s.get("best") or {}).get("epoch")
        lines.append(f"| `{run}` | {c['model']} | {s['parameters']['trainable']:,} | {c['batch_size']} | "
                     f"{c['epochs']} ({best}) | {s['device']} | {s['train_seconds'] / 60:.1f} min | {s['restarts']} |")
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+")
    p.add_argument("--sets", nargs="+", default=["textcaps_dev", "coco_karpathy5k_test"])
    p.add_argument("--base", default=RUNS, help="URL prefix of the runs folder")
    p.add_argument("--out", help="also write the Markdown here")
    args = p.parse_args(argv)
    data = collect(args.runs, args.sets, args.base)
    text = render(data, args.sets)
    print(text)
    if args.out:
        with open(args.out, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
