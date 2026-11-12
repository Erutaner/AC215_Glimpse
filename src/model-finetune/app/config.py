"""Training configuration.

Every hyperparameter lives in one dataclass. Values come from, in order:
the defaults below, an optional YAML file (`--config`), then command-line
flags (`--lora-rank 8`, `--no-amp`). The resolved config is logged to W&B and
saved next to the weights, so a run can be repeated from its own record.
"""

from __future__ import annotations

import argparse
import dataclasses
from dataclasses import dataclass
from pathlib import Path
from typing import Any

BUCKET = "gs://glimpse-512102-data"


@dataclass
class TrainConfig:
    # ---- model -------------------------------------------------------------
    model: str = "clip-vit-b32"        # a glimpse-eval model name, or open_clip:<arch>:<tag>
    loss: str = "auto"                 # auto | clip | siglip (auto: siglip when the model has a logit bias)

    # ---- LoRA --------------------------------------------------------------
    lora_rank: int = 16
    lora_alpha: float = 32.0           # update is scaled by alpha / rank
    lora_targets: str = "q,v"          # any of q,k,v (attention inputs), out (attention output), mlp
    lora_towers: str = "visual,text"

    # ---- data --------------------------------------------------------------
    # The team's saved seed-42 split of the TextCaps training set (Romy, MS3):
    # 19,757 images to train on and 2,196 development images to tune on.
    train_manifest: str = f"{BUCKET}/datasets/textcaps/splits/ms3_seed42_58e3cac9/gcs/train.jsonl"
    dev_manifest: str = f"{BUCKET}/datasets/textcaps/splits/ms3_seed42_58e3cac9/gcs/development.jsonl"
    train_pack: str = f"{BUCKET}/datasets/packs/textcaps_train_336.tar"   # holds both splits' images
    image_root: str = ""               # folder of training images; when set, the pack is not downloaded
    dev_images: int = 1000             # only when dev_manifest is empty: images held out of train_manifest
    limit: int = 0                     # use only the first N images (smoke tests); 0 = all
    crop_scale_min: float = 0.8        # random crops keep at least this share of the image area

    # ---- optimisation ------------------------------------------------------
    epochs: int = 5
    batch_size: int = 256
    lr: float = 1e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.05
    grad_clip: float = 1.0
    train_logit_scale: bool = False
    amp: bool = True
    require_gpu: bool = False          # stop at once if no GPU is visible (set by app.submit for GPU jobs)
    seed: int = 215
    num_workers: int = 4               # image-decoding threads

    # ---- run ---------------------------------------------------------------
    run_name: str = "textcaps-lora"
    output_dir: str = f"{BUCKET}/runs"  # the run is written to <output_dir>/<run_name>/
    cache_dir: str = "/tmp/glimpse-finetune"
    weights_cache: str = f"{BUCKET}/cache/weights"   # pretrained weights, one tar per model; '' = always use the Hub
    ckpt_every: int = 50               # steps between resumable checkpoints
    log_every: int = 10
    select_metric: str = "t2i/R@5"     # dev metric that picks the best epoch

    # ---- evaluation after training ------------------------------------------
    final_eval: bool = False
    eval_manifests: str = (
        f"textcaps_dev={BUCKET}/datasets/textcaps/splits/ms3_seed42_58e3cac9/gcs/development.jsonl,"
        f"coco_karpathy5k_test={BUCKET}/datasets/manifests/coco_karpathy5k_test.jsonl"
    )
    eval_gains: str = "1.0"            # LoRA strengths to score, e.g. "0.5,0.75,1.0"
    eval_cache: str = f"{BUCKET}/cache/embeddings"
    eval_limit: int = 0

    # ---- tracking ----------------------------------------------------------
    wandb: bool = False
    wandb_project: str = "glimpse"
    wandb_entity: str = ""

    def targets(self) -> tuple[str, ...]:
        return _csv(self.lora_targets)

    def towers(self) -> tuple[str, ...]:
        return _csv(self.lora_towers)

    def gains(self) -> tuple[float, ...]:
        return tuple(float(g) for g in _csv(self.eval_gains))

    def manifests(self) -> dict[str, str]:
        out = {}
        for item in _csv(self.eval_manifests):
            name, _, uri = item.partition("=")
            if not uri:
                raise ValueError(f"eval manifest {item!r} must look like name=path")
            out[name] = uri
        return out

    def run_dir(self) -> str:
        return f"{self.output_dir.rstrip('/')}/{self.run_name}"

    def validate(self) -> None:
        allowed = {"q", "k", "v", "out", "mlp"}
        bad = set(self.targets()) - allowed
        if bad or not self.targets():
            raise ValueError(f"lora_targets must be a non-empty subset of {sorted(allowed)}; got {self.lora_targets!r}")
        if set(self.towers()) - {"visual", "text"} or not self.towers():
            raise ValueError(f"lora_towers must be a subset of visual,text; got {self.lora_towers!r}")
        if self.loss not in {"auto", "clip", "siglip"}:
            raise ValueError(f"loss must be auto, clip or siglip; got {self.loss!r}")
        if self.lora_rank < 1 or self.batch_size < 2 or self.epochs < 1:
            raise ValueError("lora_rank >= 1, batch_size >= 2 and epochs >= 1 are required")
        if not 0 < self.crop_scale_min <= 1:
            raise ValueError("crop_scale_min must be in (0, 1]")
        if not self.run_name or "/" in self.run_name:
            raise ValueError("run_name must be a non-empty name without '/'")


def _csv(text: str) -> tuple[str, ...]:
    return tuple(part.strip() for part in text.split(",") if part.strip())


def _coerce(field: dataclasses.Field, value: Any) -> Any:
    kind = type(field.default)
    if kind is bool:
        if isinstance(value, str):
            return value.strip().lower() in {"1", "true", "yes", "on"}
        return bool(value)
    return kind(value)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m app.train", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", help="YAML file with any of the options below")
    for f in dataclasses.fields(TrainConfig):
        flag = "--" + f.name.replace("_", "-")
        if isinstance(f.default, bool):
            p.add_argument(flag, action=argparse.BooleanOptionalAction, default=None)
        else:
            p.add_argument(flag, type=type(f.default), default=None, help=f"default: {f.default!r}")
    return p


def load_config(argv: list[str] | None = None) -> TrainConfig:
    args = vars(build_parser().parse_args(argv))
    values: dict[str, Any] = {}
    known = {f.name: f for f in dataclasses.fields(TrainConfig)}
    if args.get("config"):
        import yaml

        loaded = yaml.safe_load(Path(args["config"]).read_text()) or {}
        unknown = set(loaded) - set(known)
        if unknown:
            raise ValueError(f"unknown options in {args['config']}: {sorted(unknown)}")
        values.update({k: _coerce(known[k], v) for k, v in loaded.items()})
    values.update({k: v for k, v in args.items() if k in known and v is not None})
    cfg = TrainConfig(**values)
    cfg.validate()
    return cfg
