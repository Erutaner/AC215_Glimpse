"""Score a finished run with glimpse-eval, before and after fine-tuning.

    python -m app.evaluate --run-dir gs://glimpse-512102-data/runs/my-run --wandb

For every evaluation manifest this scores the pretrained model and the
fine-tuned one, then runs glimpse-eval's paired bootstrap test between them.
On TextCaps the test is also reported for the captions that mention text in
the image, which is where fine-tuning is supposed to help. On COCO a
significant drop would mean the model forgot general knowledge.

`--gains` scores the adapter at several strengths. A gain of 1 is the
fine-tuned model, 0 the pretrained one; values in between trade the two off
(the weight-space interpolation of Wortsman et al., 2022, which is exact for
LoRA because the update is added to the weights).

Results go to <run-dir>/eval/: one JSON per model and dataset, one per
comparison, and before_after.md with the summary table.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from . import storage

log = logging.getLogger("glimpse.finetune.eval")

TABLE_METRICS = (("t2i", "R@1"), ("t2i", "R@5"), ("t2i", "R@10"), ("t2i", "MRR"), ("i2t", "R@5"))


def _fetch_manifest(uri: str, folder: Path, name: str) -> Path:
    """Download a manifest and, when present, its DVC pointer, so glimpse-eval
    records the DVC version of the data in every result."""
    local = storage.download(uri, folder / f"{name}.jsonl")
    pointer = uri + ".dvc"
    if storage.exists(pointer):
        storage.download(pointer, folder / f"{name}.jsonl.dvc")
    return local


def _gain_tag(run_name: str, gain: float) -> str:
    return run_name if gain == 1.0 else f"{run_name}-g{gain:.2f}"


def build_checkpoints(run_dir: str, gains: tuple[float, ...], work: Path, builder) -> tuple[str, dict[float, Path]]:
    """Merge the run's adapter into full state dicts, one per gain."""
    import torch

    from . import lora

    payload = torch.load(storage.download(storage.join(run_dir, "adapter.pt"), work / "adapter.pt"),
                         map_location="cpu", weights_only=True)
    meta = payload["meta"]
    model = builder(meta["model"])[0]
    lora.inject_lora(model, meta["rank"], meta["alpha"], tuple(meta["targets"]), tuple(meta["towers"]))
    lora.load_adapter_state_dict(model, payload["adapter"])
    paths = {}
    for gain in gains:
        paths[gain] = work / f"merged-g{gain:.2f}.pt"
        torch.save(lora.merged_state_dict(model, gain=gain), paths[gain])
    return meta["model"], paths


def _row(test: dict) -> str:
    lo, hi = test["ci"]
    star = " *" if test["significant"] else ""
    return (f"| {test['direction']} {test['metric']} | {100 * test['b']:.2f} | {100 * test['a']:.2f} | "
            f"{100 * test['diff']:+.2f} | [{100 * lo:+.2f}, {100 * hi:+.2f}] | {test['p_value']:.4f}{star} |")


def before_after_table(reports: list[dict]) -> str:
    """Markdown summary of the paired tests (a = fine-tuned, b = pretrained)."""
    lines = []
    for rep in reports:
        scopes = []
        for t in rep["tests"]:
            if t["scope"] not in scopes:
                scopes.append(t["scope"])
        for scope in scopes:
            title = rep["dataset"] if scope == "all" else f"{rep['dataset']}, captions with {scope}"
            lines += [f"**{rep['a']} vs {rep['b']} on {title}**", "",
                      "| metric | pretrained | fine-tuned | diff | 95% CI | p |", "|---|---|---|---|---|---|"]
            for direction, metric in TABLE_METRICS:
                for t in rep["tests"]:
                    if (t["scope"], t["direction"], t["metric"]) == (scope, direction, metric):
                        lines.append(_row(t))
            lines.append("")
    lines.append("Values in %. Paired cluster bootstrap over images; * marks p < 0.05.")
    return "\n".join(lines) + "\n"


def run(run_dir: str, manifests: dict[str, str], gains: tuple[float, ...] = (1.0,),
        cache_dir: str | None = None, work_dir: str = "/tmp/glimpse-finetune", limit: int = 0,
        wandb: bool = False, wandb_project: str = "glimpse", wandb_entity: str = "",
        batch_size: int = 128, workers: int = 16, builder=None) -> dict:
    from glimpse_eval import cli as ge

    if builder is None:
        from .train import build_model as builder

    run_name = run_dir.rstrip("/").rsplit("/", 1)[-1]
    work = Path(work_dir) / "eval" / run_name
    out = work / "results"
    out.mkdir(parents=True, exist_ok=True)
    model_name, checkpoints = build_checkpoints(run_dir, gains, work, builder)
    common = dict(out_dir=str(out), cache_dir=cache_dir, limit=limit or None, wandb=wandb,
                  wandb_project=wandb_project, wandb_entity=wandb_entity or None,
                  # Evaluation images are read one by one from the bucket; the wait is
                  # network, so many reader threads help.
                  encoder_kwargs={"batch_size": batch_size, "num_workers": workers})
    reports, results = [], {}
    for name, uri in manifests.items():
        manifest = _fetch_manifest(uri, work / "manifests", name)
        base = ge.run_eval(model_name, str(manifest), tag=model_name, **common)
        ge.print_result(base)
        results[f"{model_name}/{name}"] = base
        for gain, checkpoint in checkpoints.items():
            tag = _gain_tag(run_name, gain)
            tuned = ge.run_eval(model_name, str(manifest), checkpoint=str(checkpoint), tag=tag, **common)
            ge.print_result(tuned)
            results[f"{tag}/{name}"] = tuned
            report = ge.compare(str(out / tuned["ranks_file"].replace(".npz", ".json")),
                                str(out / base["ranks_file"].replace(".npz", ".json")),
                                wandb=wandb, wandb_project=wandb_project, wandb_entity=wandb_entity or None)
            ge.print_compare(report)
            (out / f"compare__{tag}__{name}.json").write_text(json.dumps(report, indent=2))
            reports.append(report)
    table = before_after_table(reports)
    # The default sets write before_after.md; any other selection gets its own
    # file, so a later evaluation never overwrites the main table of the run.
    from .config import TrainConfig

    default_sets = set(TrainConfig().manifests())
    table_name = "before_after.md" if set(manifests) == default_sets else f"before_after__{'__'.join(manifests)}.md"
    (out / table_name).write_text(table)
    print("\n" + table)
    for path in sorted(out.iterdir()):
        if path.suffix in {".json", ".md", ".npz"}:
            storage.upload(path, storage.join(run_dir, "eval", path.name))
    log.info("evaluation written to %s", storage.join(run_dir, "eval"))
    return {"reports": reports,
            "summary": {key: {"t2i_R@5": r["t2i"]["R@5"]["value"], "i2t_R@5": r["i2t"]["R@5"]["value"],
                              "wandb_url": r.get("wandb_url")} for key, r in results.items()}}


def main(argv: list[str] | None = None) -> int:
    from .config import TrainConfig

    defaults = TrainConfig()
    p = argparse.ArgumentParser(prog="python -m app.evaluate", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", required=True, help="folder of a finished run (holds adapter.pt)")
    p.add_argument("--manifests", default=defaults.eval_manifests, help="name=path pairs, comma separated")
    p.add_argument("--gains", default="1.0", help="adapter strengths to score, comma separated")
    p.add_argument("--cache-dir", default=defaults.eval_cache, help="embedding cache; '' to disable")
    p.add_argument("--work-dir", default=defaults.cache_dir)
    p.add_argument("--limit", type=int, default=0, help="first N images of each manifest (smoke tests)")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--workers", type=int, default=16, help="threads that read evaluation images")
    p.add_argument("--wandb", action="store_true")
    p.add_argument("--wandb-project", default=defaults.wandb_project)
    p.add_argument("--wandb-entity", default="")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, stream=sys.stdout,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    storage.quiet_libraries()
    probe = TrainConfig(eval_manifests=args.manifests, eval_gains=args.gains)
    run(args.run_dir, probe.manifests(), gains=probe.gains(), cache_dir=args.cache_dir or None,
        work_dir=args.work_dir, limit=args.limit, wandb=args.wandb, wandb_project=args.wandb_project,
        wandb_entity=args.wandb_entity, batch_size=args.batch_size, workers=args.workers)
    return 0


if __name__ == "__main__":
    sys.exit(main())
