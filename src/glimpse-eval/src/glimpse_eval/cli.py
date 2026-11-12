"""The `glimpse-eval` command.

    glimpse-eval prepare-coco      COCO captions JSON  -> manifest
    glimpse-eval prepare-textcaps  TextCaps JSON (+OCR) -> manifest
    glimpse-eval evaluate          score one model on one manifest
    glimpse-eval compare           paired significance test between two results
    glimpse-eval leakage           check train images against eval images
    glimpse-eval models            list the registered models
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

from . import metrics, prepare, stats
from .cache import EmbeddingCache
from .leakage import find_leaks
from .manifest import EvalSet, load_manifest
from .models import REGISTRY, Timer, available, get_encoder
from .tracking import Tracker

T2I_METRICS = ("R@1", "R@5", "R@10", "MRR")


def _metric_block(ranks: np.ndarray, groups, ks, n_boot: int, seed: int) -> dict:
    block = {}
    for name, values in metrics.per_query(ranks, ks).items():
        block[name] = stats.bootstrap_ci(values, groups, n_boot=n_boot, seed=seed).as_dict()
    block["medR"] = float(np.median(ranks))
    block["n"] = int(len(ranks))
    return block


def _slice_labels(ds: EvalSet, key: str | None) -> np.ndarray | None:
    if not key:
        return None
    labels = [str(m.get(key)) if key in m else "" for m in ds.caption_meta]
    if not any(labels):
        return None
    return np.asarray(labels)


def run_eval(model: str, manifest: str, checkpoint: str | None = None, image_root: str | None = None,
             out_dir: str = "results", cache_dir: str | None = None, slice_key: str | None = "mentions_text",
             ks=(1, 5, 10), n_boot: int = 1000, seed: int = 0, limit: int | None = None,
             tag: str | None = None, wandb: bool = False, wandb_project: str = "glimpse-eval",
             wandb_entity: str | None = None, encoder_kwargs: dict | None = None) -> dict:
    ds = load_manifest(manifest, image_root=image_root, limit=limit)
    enc = get_encoder(model, checkpoint=checkpoint, **(encoder_kwargs or {}))
    cache = EmbeddingCache(cache_dir)

    with Timer() as t_img:
        img_emb, img_hit = cache.get_or_compute(
            cache.key(enc.fingerprint, ds.fingerprint, "image"), lambda: enc.encode_images(ds.image_paths))
    with Timer() as t_txt:
        txt_emb, txt_hit = cache.get_or_compute(
            cache.key(enc.fingerprint, ds.fingerprint, "text"), lambda: enc.encode_texts(ds.captions))

    with Timer() as t_rank:
        r_t2i = metrics.t2i_ranks(txt_emb, img_emb, ds.caption_image)
        r_i2t = metrics.i2t_ranks(txt_emb, img_emb, ds.caption_image)

    label = tag or (model + ("+ft" if checkpoint else ""))
    result = {
        "model": model,
        "label": label,
        "checkpoint": checkpoint,
        "encoder_fingerprint": enc.fingerprint,
        "dataset": ds.name,
        "manifest": str(manifest),
        "dataset_fingerprint": ds.fingerprint,
        "n_images": ds.n_images,
        "n_captions": ds.n_captions,
        "embedding_dim": int(img_emb.shape[1]),
        "seed": seed,
        "n_boot": n_boot,
        "ci_method": "percentile cluster bootstrap (clusters = images)",
        "t2i": _metric_block(r_t2i, ds.caption_image, ks, n_boot, seed),
        "i2t": _metric_block(r_i2t, None, ks, n_boot, seed),
        "slices": {},
        "timing_s": {
            "encode_images": None if img_hit else round(t_img.seconds, 2),
            "encode_texts": None if txt_hit else round(t_txt.seconds, 2),
            "ranking": round(t_rank.seconds, 2),
            "images_per_s": None if img_hit else round(ds.n_images / max(t_img.seconds, 1e-9), 1),
        },
        "cache": {"image_hit": img_hit, "text_hit": txt_hit},
    }

    labels = _slice_labels(ds, slice_key)
    if labels is not None:
        for value in sorted(set(labels.tolist()) - {""}):
            mask = labels == value
            result["slices"][f"{slice_key}={value}"] = _metric_block(
                r_t2i[mask], ds.caption_image[mask], ks, n_boot, seed)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{label.replace('/', '_').replace(':', '_')}__{ds.name}"
    np.savez_compressed(out / f"{stem}.npz", t2i=r_t2i, i2t=r_i2t, caption_image=ds.caption_image,
                        slice_labels=labels if labels is not None else np.asarray([], dtype=str),
                        slice_key=np.asarray(slice_key or ""))
    result["ranks_file"] = f"{stem}.npz"

    tracker = Tracker(wandb, wandb_project, f"eval/{label}/{ds.name}", entity=wandb_entity,
                      tags=[ds.name, model], config={k: result[k] for k in (
                          "model", "label", "checkpoint", "encoder_fingerprint", "dataset",
                          "dataset_fingerprint", "n_images", "n_captions", "seed", "n_boot")})
    flat = {}
    for direction in ("t2i", "i2t"):
        for m in T2I_METRICS:
            flat[f"{direction}/{m}"] = result[direction][m]["value"]
            flat[f"{direction}/{m}_ci_low"], flat[f"{direction}/{m}_ci_high"] = result[direction][m]["ci"]
        flat[f"{direction}/medR"] = result[direction]["medR"]
    for name, block in result["slices"].items():
        for m in T2I_METRICS:
            flat[f"slice/{name}/t2i/{m}"] = block[m]["value"]
    if result["timing_s"]["images_per_s"]:
        flat["throughput/images_per_s"] = result["timing_s"]["images_per_s"]
    tracker.summary(flat)
    rows = [[d, m, result[d][m]["value"], *result[d][m]["ci"]] for d in ("t2i", "i2t") for m in T2I_METRICS]
    rows += [[f"t2i [{s}]", m, b[m]["value"], *b[m]["ci"]] for s, b in result["slices"].items() for m in T2I_METRICS]
    tracker.table("metrics", ["direction", "metric", "value", "ci_low", "ci_high"], rows)
    result["wandb_url"] = tracker.url
    tracker.finish()

    (out / f"{stem}.json").write_text(json.dumps(result, indent=2))
    return result


def compare(a_json: str, b_json: str, n_boot: int = 10000, seed: int = 0, alpha: float = 0.05,
            wandb: bool = False, wandb_project: str = "glimpse-eval", wandb_entity: str | None = None) -> dict:
    a, b = json.loads(Path(a_json).read_text()), json.loads(Path(b_json).read_text())
    if a["dataset_fingerprint"] != b["dataset_fingerprint"]:
        raise SystemExit(f"different data versions: {a['dataset_fingerprint']} vs {b['dataset_fingerprint']}")
    ra = np.load(Path(a_json).parent / a["ranks_file"])
    rb = np.load(Path(b_json).parent / b["ranks_file"])
    groups = ra["caption_image"]
    report = {"a": a["label"], "b": b["label"], "dataset": a["dataset"],
              "dataset_fingerprint": a["dataset_fingerprint"], "alpha": alpha, "tests": []}

    def add(scope: str, direction: str, x: np.ndarray, y: np.ndarray, g):
        px, py = metrics.per_query(x), metrics.per_query(y)
        for m in T2I_METRICS:
            res = stats.paired_bootstrap(px[m], py[m], g, n_boot=n_boot, alpha=alpha, seed=seed)
            report["tests"].append({"scope": scope, "direction": direction, "metric": m,
                                    "a": float(px[m].mean()), "b": float(py[m].mean()), **res})

    add("all", "t2i", ra["t2i"], rb["t2i"], groups)
    add("all", "i2t", ra["i2t"], rb["i2t"], None)
    labels = ra["slice_labels"]
    if labels.size:
        key = str(ra["slice_key"])
        for value in sorted(set(labels.tolist()) - {""}):
            mask = labels == value
            add(f"{key}={value}", "t2i", ra["t2i"][mask], rb["t2i"][mask], groups[mask])

    tracker = Tracker(wandb, wandb_project, f"compare/{a['label']}-vs-{b['label']}/{a['dataset']}",
                      entity=wandb_entity, job_type="compare",
                      config={"a": a["label"], "b": b["label"], "dataset": a["dataset"],
                              "dataset_fingerprint": a["dataset_fingerprint"], "n_boot": n_boot})
    tracker.table("paired_tests", ["scope", "direction", "metric", "a", "b", "diff", "ci_low", "ci_high", "p_value"],
                  [[t["scope"], t["direction"], t["metric"], t["a"], t["b"], t["diff"], *t["ci"], t["p_value"]]
                   for t in report["tests"]])
    tracker.finish()
    return report


def _fmt_ci(block: dict) -> str:
    v, (lo, hi) = block["value"], block["ci"]
    if np.isnan(lo):
        return f"{100 * v:6.2f}" if v <= 1 else f"{v:.3f}"
    return f"{100 * v:6.2f} [{100 * lo:5.2f}, {100 * hi:5.2f}]"


def print_result(r: dict) -> None:
    print(f"\n{r['label']} on {r['dataset']}  ({r['n_images']} images, {r['n_captions']} captions, "
          f"data {r['dataset_fingerprint']})")
    print(f"{'':22s}" + "".join(f"{m:>24s}" for m in T2I_METRICS) + f"{'medR':>7s}")
    rows = [("text -> image", r["t2i"]), ("image -> text", r["i2t"])]
    rows += [(f"  t2i [{k}]", v) for k, v in r["slices"].items()]
    for name, block in rows:
        print(f"{name:22s}" + "".join(f"{_fmt_ci(block[m]):>24s}" for m in T2I_METRICS) + f"{block['medR']:7.0f}")
    print("Values in %, 95% cluster-bootstrap CI in brackets.")
    if r.get("wandb_url"):
        print(f"W&B: {r['wandb_url']}")


def print_compare(rep: dict) -> None:
    print(f"\n{rep['a']}  vs  {rep['b']}  on {rep['dataset']}  (diff = a - b, paired bootstrap)")
    print(f"{'scope':24s}{'dir':5s}{'metric':>7s}{'a':>9s}{'b':>9s}{'diff':>9s}{'95% CI':>20s}{'p':>9s}")
    for t in rep["tests"]:
        star = " *" if t["significant"] else ""
        print(f"{t['scope']:24s}{t['direction']:5s}{t['metric']:>7s}{100 * t['a']:9.2f}{100 * t['b']:9.2f}"
              f"{100 * t['diff']:+9.2f}{'[%+.2f, %+.2f]' % (100 * t['ci'][0], 100 * t['ci'][1]):>20s}"
              f"{t['p_value']:9.4f}{star}")
    print(f"* significant at alpha = {rep['alpha']}")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="glimpse-eval", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    pc = sub.add_parser("prepare-coco", help="COCO captions JSON -> manifest")
    pc.add_argument("--captions", required=True, help="captions_val2017.json")
    pc.add_argument("--images-dir", required=True, help="folder or gs:// prefix holding val2017 images")
    pc.add_argument("--out", required=True)
    pc.add_argument("--limit", type=int)

    pt = sub.add_parser("prepare-textcaps", help="TextCaps JSON (+ OCR) -> manifest")
    pt.add_argument("--captions", required=True, help="TextCaps_0.1_val.json or _train.json")
    pt.add_argument("--images-dir", required=True, help="folder or gs:// prefix holding train_images")
    pt.add_argument("--ocr", help="TextVQA_Rosetta_OCR_v0.2_<split>.json for the text-in-image slice")
    pt.add_argument("--out", required=True)
    pt.add_argument("--limit", type=int)

    pe = sub.add_parser("evaluate", help="score one model on one manifest")
    pe.add_argument("--model", required=True, help=f"one of {', '.join(sorted(REGISTRY))} or open_clip:<arch>:<tag>")
    pe.add_argument("--checkpoint", help="fine-tuned state dict (LoRA merged)")
    pe.add_argument("--manifest", required=True)
    pe.add_argument("--image-root")
    pe.add_argument("--tag", help="label for this model in results and W&B")
    pe.add_argument("--out-dir", default="results")
    pe.add_argument("--cache-dir", default=os.environ.get("GLIMPSE_EVAL_CACHE", ".cache/embeddings"))
    pe.add_argument("--no-cache", action="store_true")
    pe.add_argument("--slice-key", default="mentions_text", help="caption_meta field to slice by ('' to skip)")
    pe.add_argument("--ks", type=int, nargs="+", default=[1, 5, 10])
    pe.add_argument("--n-boot", type=int, default=1000)
    pe.add_argument("--seed", type=int, default=0)
    pe.add_argument("--limit", type=int, help="first N images only (smoke tests)")
    pe.add_argument("--batch-size", type=int, default=64)
    pe.add_argument("--device")
    pe.add_argument("--wandb", action="store_true")
    pe.add_argument("--wandb-project", default="glimpse-eval")
    pe.add_argument("--wandb-entity")

    pp = sub.add_parser("compare", help="paired bootstrap test between two evaluate results")
    pp.add_argument("a", help="results JSON of model A (e.g. fine-tuned)")
    pp.add_argument("b", help="results JSON of model B (e.g. zero-shot)")
    pp.add_argument("--n-boot", type=int, default=10000)
    pp.add_argument("--alpha", type=float, default=0.05)
    pp.add_argument("--seed", type=int, default=0)
    pp.add_argument("--out", help="write the report JSON here")
    pp.add_argument("--wandb", action="store_true")
    pp.add_argument("--wandb-project", default="glimpse-eval")
    pp.add_argument("--wandb-entity")

    pl = sub.add_parser("leakage", help="find train images that also appear in an eval set")
    pl.add_argument("--train", required=True, help="training manifest")
    pl.add_argument("--eval", required=True, nargs="+", help="one or more eval manifests")
    pl.add_argument("--max-distance", type=int, default=4, help="dHash Hamming distance for near duplicates")
    pl.add_argument("--out", help="write the report JSON here")
    pl.add_argument("--fail-on-leak", action="store_true", help="exit 1 if any overlap is found (for CI)")

    sub.add_parser("models", help="list registered models")

    args = p.parse_args(argv)

    if args.cmd == "prepare-coco":
        path = prepare.coco(args.captions, args.images_dir, args.out, limit=args.limit)
        print(f"wrote {path}")
    elif args.cmd == "prepare-textcaps":
        path = prepare.textcaps(args.captions, args.images_dir, args.out, ocr_json=args.ocr, limit=args.limit)
        print(f"wrote {path}")
    elif args.cmd == "evaluate":
        kwargs = {"batch_size": args.batch_size}
        if args.device:
            kwargs["device"] = args.device
        r = run_eval(args.model, args.manifest, checkpoint=args.checkpoint, image_root=args.image_root,
                     out_dir=args.out_dir, cache_dir=None if args.no_cache else args.cache_dir,
                     slice_key=args.slice_key or None, ks=tuple(args.ks), n_boot=args.n_boot,
                     seed=args.seed, limit=args.limit, tag=args.tag, wandb=args.wandb,
                     wandb_project=args.wandb_project, wandb_entity=args.wandb_entity,
                     encoder_kwargs=kwargs)
        print_result(r)
    elif args.cmd == "compare":
        rep = compare(args.a, args.b, n_boot=args.n_boot, seed=args.seed, alpha=args.alpha,
                      wandb=args.wandb, wandb_project=args.wandb_project, wandb_entity=args.wandb_entity)
        print_compare(rep)
        if args.out:
            Path(args.out).write_text(json.dumps(rep, indent=2))
    elif args.cmd == "leakage":
        train = load_manifest(args.train)
        reports = {}
        leaked = 0
        for ev in args.eval:
            ds = load_manifest(ev)
            rep = find_leaks(train.image_paths, ds.image_paths, max_distance=args.max_distance)
            reports[ev] = rep
            leaked += len(rep["leaked_eval_images"])
            print(f"{ev}: {len(rep['exact'])} exact, {len(rep['near'])} near duplicates "
                  f"({len(rep['leaked_eval_images'])} of {rep['n_eval']} eval images affected)")
        if args.out:
            Path(args.out).write_text(json.dumps(reports, indent=2))
        if leaked and args.fail_on_leak:
            return 1
    elif args.cmd == "models":
        print("\n".join(available()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
