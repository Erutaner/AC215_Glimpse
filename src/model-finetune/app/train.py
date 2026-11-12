"""Fine-tune a CLIP-family model with LoRA on an image-caption manifest.

    python -m app.train --config configs/textcaps_lora.yaml --run-name my-run --wandb

What one run does:
  1. Reads the training manifest, holds out a dev set, fetches the image pack.
  2. Loads the pretrained model the same way glimpse-eval does, freezes it and
     attaches LoRA adapters.
  3. Scores the untouched model on the dev set (the zero-shot baseline).
  4. Trains with the contrastive loss the model was pretrained with. After each
     epoch it scores the dev set and keeps the best adapter.
  5. Writes to <output_dir>/<run_name>/:
        adapter.pt    the LoRA tensors and how they were made (a few MB)
        merged.pt     a plain state dict with the adapters folded in; loads into
                      an unmodified open_clip model, glimpse-eval and the
                      embedding service
        summary.json  config, data fingerprints, metrics per epoch, timings
        ckpt/last.pt  resumable state

Spot VMs can be taken away at any time. The job checkpoints every
`ckpt_every` steps and on SIGTERM; started again with the same run name it
continues from the last checkpoint with the batches it would have seen, and
the W&B run continues under the same id.
"""

from __future__ import annotations

import dataclasses
import logging
import math
import os
import platform
import re
import signal
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils import parametrize

from . import data, lora, losses, storage, weights
from .config import TrainConfig, load_config

log = logging.getLogger("glimpse.finetune")

# Fields that may differ between the first start of a run and a restart.
_RESUME_FREE = {"cache_dir", "weights_cache", "ckpt_every", "log_every", "num_workers", "output_dir", "wandb", "require_gpu",
                "wandb_project", "wandb_entity", "final_eval", "eval_manifests", "eval_gains",
                "eval_cache", "eval_limit", "image_root", "train_pack"}


def build_model(name: str):
    """Create the pretrained model exactly as glimpse-eval does, so that a
    merged checkpoint from here loads there."""
    import open_clip
    from glimpse_eval.models import REGISTRY

    if name in REGISTRY:
        arch, tag = REGISTRY[name]
    elif name.startswith("open_clip:"):
        _, arch, tag = name.split(":", 2)
    else:
        raise KeyError(f"unknown model {name!r}; use one of {sorted(REGISTRY)} or open_clip:<arch>:<tag>")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model, preprocess_train, preprocess_val = open_clip.create_model_and_transforms(arch, pretrained=tag)
    for warning in caught:
        if "QuickGELU" in str(warning.message):
            # open_clip only warns here; the model then scores about a point of Recall@5 lower.
            raise ValueError(f"{name}: the {tag!r} weights were trained with QuickGELU but the {arch!r} "
                             f"config builds GELU; use the '{arch}-quickgelu' config")
        log.warning("open_clip: %s", warning.message)
    # Replace open_clip's training transform with one that takes its randomness
    # from a seed and can run in threads; size and normalisation stay the model's.
    pre = open_clip.get_model_preprocess_cfg(model)
    size = pre["size"][0] if isinstance(pre["size"], (tuple, list)) else pre["size"]
    preprocess_train = data.SeededCrop(size, pre["mean"], pre["std"])
    return model, preprocess_train, preprocess_val, open_clip.get_tokenizer(arch)


def lr_at(step: int, total_steps: int, base_lr: float, warmup_steps: int) -> float:
    """Linear warmup, then cosine decay to zero."""
    if step < warmup_steps:
        return base_lr * (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return base_lr * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))


def _autocast(device: torch.device, enabled: bool):
    return torch.autocast(device_type=device.type, dtype=torch.float16,
                          enabled=enabled and device.type == "cuda")


@torch.no_grad()
def encode_images(model, dataset, device, amp: bool, batch_size: int, num_workers: int) -> np.ndarray:
    loader = data.ThreadLoader(dataset, data.sequential_batches(len(dataset), batch_size), num_workers)
    model.eval()
    out = []
    with parametrize.cached():
        for images in loader:
            with _autocast(device, amp):
                feats = model.encode_image(images.to(device, non_blocking=True), normalize=True)
            out.append(feats.float().cpu().numpy())
    return np.concatenate(out)


@torch.no_grad()
def encode_texts(model, tokenizer, texts: list[str], device, amp: bool, batch_size: int) -> np.ndarray:
    model.eval()
    out = []
    with parametrize.cached():
        for s in range(0, len(texts), batch_size):
            tokens = tokenizer(texts[s:s + batch_size]).to(device)
            with _autocast(device, amp):
                feats = model.encode_text(tokens, normalize=True)
            out.append(feats.float().cpu().numpy())
    return np.concatenate(out)


def dev_metrics(model, tokenizer, dev_records, image_dir, transform, device, cfg: TrainConfig) -> dict:
    """Retrieval metrics on the dev set, computed by glimpse-eval's own code so
    the numbers mean the same thing as in the final evaluation."""
    from glimpse_eval import metrics

    captions, owner = data.flatten_captions(dev_records)
    owner = np.asarray(owner, dtype=np.int64)
    amp = cfg.amp
    img = encode_images(model, data.Images(dev_records, image_dir, transform), device, amp,
                        cfg.batch_size, cfg.num_workers)
    txt = encode_texts(model, tokenizer, captions, device, amp, cfg.batch_size * 2)
    out = {}
    for direction, ranks in (("t2i", metrics.t2i_ranks(txt, img, owner)),
                             ("i2t", metrics.i2t_ranks(txt, img, owner))):
        for key, value in metrics.summarize(ranks).items():
            if key != "n":
                out[f"{direction}/{key}"] = float(value)
    return out


def _run_id(run_name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]", "-", run_name)[:64]


def _versions() -> dict:
    out = {"python": platform.python_version(), "torch": torch.__version__}
    try:
        import open_clip

        out["open_clip"] = open_clip.__version__
    except ImportError:
        pass
    return out


def _save_checkpoint(run_dir: str, work: Path, name: str, payload: dict) -> None:
    local = work / name
    torch.save(payload, local)
    storage.upload(local, storage.join(run_dir, "ckpt", name))


def _load_checkpoint(run_dir: str, work: Path, name: str) -> dict | None:
    remote = storage.join(run_dir, "ckpt", name)
    if not storage.exists(remote):
        return None
    local = storage.download(remote, work / ("resume-" + name))
    return torch.load(local, map_location="cpu", weights_only=True)


def _resume_key(cfg: TrainConfig) -> dict:
    return {k: v for k, v in dataclasses.asdict(cfg).items() if k not in _RESUME_FREE}


def run(cfg: TrainConfig, builder=build_model) -> dict:
    started = time.time()
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if cfg.require_gpu and device.type != "cuda":
        raise RuntimeError(
            "require_gpu is set but PyTorch sees no GPU. "
            f"NVIDIA_VISIBLE_DEVICES={os.environ.get('NVIDIA_VISIBLE_DEVICES')!r} "
            f"LD_LIBRARY_PATH={os.environ.get('LD_LIBRARY_PATH')!r} "
            f"/usr/local/nvidia exists: {Path('/usr/local/nvidia').exists()} "
            f"/dev/nvidia0 exists: {Path('/dev/nvidia0').exists()} "
            f"torch built for CUDA {torch.version.cuda}")
    use_amp = cfg.amp and device.type == "cuda"
    run_dir = cfg.run_dir()
    work = Path(cfg.cache_dir) / "runs" / cfg.run_name
    work.mkdir(parents=True, exist_ok=True)
    log.info("run %s -> %s on %s", cfg.run_name, run_dir,
             torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu")

    # ---- data ----------------------------------------------------------------
    records = data.load_records(cfg.train_manifest, cfg.limit)
    if cfg.dev_manifest:
        # A fixed development set shared by the team: train on the whole training manifest.
        train_recs = records
        dev_recs = data.load_records(cfg.dev_manifest, max(8, cfg.limit // 5) if cfg.limit else 0)
        shared = {r["image_id"] for r in train_recs} & {r["image_id"] for r in dev_recs}
        if shared:
            raise ValueError(f"{len(shared)} images are in both the training and the development manifest, "
                             f"e.g. {sorted(shared)[:3]}")
    else:
        dev_n = min(cfg.dev_images, len(records) // 5)
        train_recs, dev_recs = data.split_dev(records, dev_n, cfg.seed)
    if cfg.image_root:
        image_dir, pack_sha = Path(cfg.image_root), None
    else:
        image_dir = data.fetch_pack(cfg.train_pack, cfg.cache_dir)
        pack_sha = (image_dir / ".complete").read_text().strip()
    data.check_images(train_recs + dev_recs, image_dir)
    steps_per_epoch = len(train_recs) // cfg.batch_size
    if steps_per_epoch == 0:
        raise ValueError(f"batch_size={cfg.batch_size} is larger than the {len(train_recs)} training images")
    total_steps = steps_per_epoch * cfg.epochs
    warmup_steps = max(1, round(cfg.warmup_ratio * total_steps))
    log.info("data: %d train images, %d dev images, %d steps per epoch, %d steps in total",
             len(train_recs), len(dev_recs), steps_per_epoch, total_steps)

    # ---- model ---------------------------------------------------------------
    restored = weights.restore(cfg.model, cfg.weights_cache)
    cached_before = weights.snapshot()
    model, preprocess_train, preprocess_val, tokenizer = builder(cfg.model)
    if not restored:
        weights.save(cfg.model, cfg.weights_cache, cached_before)
    if getattr(preprocess_train, "seeded", False):
        preprocess_train.scale = (cfg.crop_scale_min, 1.0)
    adapted = lora.inject_lora(model, cfg.lora_rank, cfg.lora_alpha, cfg.targets(), cfg.towers())
    model.to(device)
    logit_bias = getattr(model, "logit_bias", None)
    loss_name = losses.pick_loss(cfg.loss, logit_bias is not None)
    trainable = lora.lora_parameters(model)
    groups = [{"params": trainable, "weight_decay": cfg.weight_decay}]
    extra = []
    if cfg.train_logit_scale:
        extra = [model.logit_scale] + ([logit_bias] if logit_bias is not None else [])
        for p in extra:
            p.requires_grad_(True)
        groups.append({"params": extra, "weight_decay": 0.0})
    optimizer = torch.optim.AdamW(groups, lr=cfg.lr, betas=(0.9, 0.98), eps=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    counts = lora.count_parameters(model)
    log.info("model %s: %d adapted weights, %s trainable of %s parameters (%.2f%%), %s loss",
             cfg.model, len(adapted), f"{counts['trainable']:,}", f"{counts['total']:,}",
             100 * counts["trainable"] / counts["total"], loss_name)

    # ---- resume --------------------------------------------------------------
    state = {"step": 0, "epoch": 0, "batch": 0, "history": [], "best": None,
             "baseline": None, "done": False, "train_seconds": 0.0, "restarts": 0}
    ckpt = _load_checkpoint(run_dir, work, "last.pt")
    if ckpt is not None:
        if ckpt["resume_key"] != _resume_key(cfg):
            changed = sorted(k for k, v in _resume_key(cfg).items() if ckpt["resume_key"].get(k) != v)
            raise ValueError(f"{run_dir} already holds a run with different settings ({changed}); "
                             "pick another --run-name")
        lora.load_adapter_state_dict(model, ckpt["adapter"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scaler.load_state_dict(ckpt["scaler"])
        for p, value in zip(extra, ckpt.get("extra", [])):
            p.data.copy_(value)
        state = ckpt["state"]
        state["restarts"] += 1
        log.info("resumed from step %d (epoch %d, batch %d), restart %d",
                 state["step"], state["epoch"], state["batch"], state["restarts"])

    def checkpoint() -> None:
        _save_checkpoint(run_dir, work, "last.pt", {
            "adapter": lora.adapter_state_dict(model), "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(), "extra": [p.detach().cpu() for p in extra],
            "state": state, "resume_key": _resume_key(cfg)})

    # ---- tracking ------------------------------------------------------------
    facts = {
        "loss_name": loss_name, "adapted_weights": len(adapted), "parameters": counts,
        "train_images": len(train_recs), "dev_images_used": len(dev_recs),
        "steps_per_epoch": steps_per_epoch, "total_steps": total_steps,
        "train_manifest_sha256": None, "dev_manifest_sha256": None, "train_pack_sha256": pack_sha,
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "versions": _versions(),
        "git_sha": os.environ.get("GLIMPSE_GIT_SHA", ""),
        "image": os.environ.get("GLIMPSE_IMAGE", ""),
        "vertex_job": os.environ.get("CLOUD_ML_JOB_ID", ""),
        "wandb_url": None,
    }
    manifest_local = storage.download(cfg.train_manifest, work / "train_manifest.jsonl")
    facts["train_manifest_sha256"] = storage.sha256_file(manifest_local)
    if cfg.dev_manifest:
        facts["dev_manifest_sha256"] = storage.sha256_file(
            storage.download(cfg.dev_manifest, work / "dev_manifest.jsonl"))
    tracker = None
    if cfg.wandb:
        import wandb

        tracker = wandb.init(project=cfg.wandb_project, entity=cfg.wandb_entity or None,
                             name=cfg.run_name, id=_run_id(cfg.run_name), resume="allow",
                             job_type="train", config={**dataclasses.asdict(cfg), **facts})
        tracker.define_metric("dev/*", step_metric="epoch")
        facts["wandb_url"] = tracker.url

    def track(values: dict, step: int | None = None) -> None:
        if tracker is not None:
            tracker.log(values, step=step)

    # ---- zero-shot baseline on the dev set -------------------------------------
    select = cfg.select_metric
    if dev_recs and state["baseline"] is None:
        state["baseline"] = dev_metrics(model, tokenizer, dev_recs, image_dir, preprocess_val, device, cfg)
        log.info("epoch 0 (zero-shot) dev: %s",
                 "  ".join(f"{k}={100 * v:.2f}" for k, v in state["baseline"].items() if "R@" in k))
        track({"epoch": 0, **{f"dev/{k}": v for k, v in state["baseline"].items()}}, step=0)

    # ---- training ------------------------------------------------------------
    stop = {"requested": False}

    def on_sigterm(signum, frame):  # Spot preemption gives about 30 seconds of notice
        stop["requested"] = True

    signal.signal(signal.SIGTERM, on_sigterm)
    started = time.time()                # train_seconds counts the training loop, not the setup above
    workers = cfg.num_workers
    window: list[float] = []
    epoch_losses: list[float] = []
    seen, tick = 0, time.time()
    for epoch in range(state["epoch"], cfg.epochs):
        if state["done"]:
            break
        batches = data.epoch_batches(len(train_recs), cfg.batch_size, cfg.seed, epoch, state["batch"])
        dataset = data.CaptionImages(train_recs, image_dir, preprocess_train, cfg.seed, epoch)
        loader = data.ThreadLoader(dataset, batches, workers)
        model.train()
        for images, captions in loader:
            lr = lr_at(state["step"], total_steps, cfg.lr, warmup_steps)
            for group in optimizer.param_groups:
                group["lr"] = lr
            images = images.to(device, non_blocking=True)
            tokens = tokenizer(list(captions)).to(device)
            with parametrize.cached(), _autocast(device, use_amp):
                image_features = model.encode_image(images, normalize=True)
                text_features = model.encode_text(tokens, normalize=True)
            scale = model.logit_scale.exp().float()
            if loss_name == "siglip":
                loss = losses.siglip_loss(image_features.float(), text_features.float(), scale, logit_bias.float())
            else:
                loss = losses.clip_loss(image_features.float(), text_features.float(), scale)
            if not torch.isfinite(loss):
                raise RuntimeError(f"loss became {loss.item()} at step {state['step']}")
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            if cfg.grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable + extra, cfg.grad_clip)
            scaler.step(optimizer)
            scaler.update()

            state["step"] += 1
            state["batch"] += 1
            value = float(loss.item())
            window.append(value)
            epoch_losses.append(value)
            seen += len(images)
            if state["step"] % cfg.log_every == 0 or state["step"] == total_steps:
                now = time.time()
                rate = seen / max(now - tick, 1e-9)
                mean = sum(window) / len(window)
                log.info("step %d/%d  epoch %d  loss %.4f  lr %.2e  %.0f img/s",
                         state["step"], total_steps, epoch + 1, mean, lr, rate)
                track({"train/loss": mean, "train/lr": lr, "train/images_per_s": rate,
                       "train/logit_scale": float(scale.item()),
                       "train/epoch": state["step"] / steps_per_epoch}, step=state["step"])
                window, seen, tick = [], 0, now
            if stop["requested"] or state["step"] % cfg.ckpt_every == 0:
                state["train_seconds"] += time.time() - started
                started = time.time()
                checkpoint()
            if stop["requested"]:
                log.warning("SIGTERM received: checkpoint saved at step %d, exiting so the job restarts",
                            state["step"])
                if tracker is not None:
                    tracker.finish(exit_code=143)
                sys.exit(143)

        # ---- end of epoch: score the dev set, keep the best adapter ----------------
        state["epoch"], state["batch"] = epoch + 1, 0
        entry = {"epoch": epoch + 1, "step": state["step"],
                 "train_loss": sum(epoch_losses) / max(1, len(epoch_losses))}
        epoch_losses = []
        if dev_recs:
            entry.update(dev_metrics(model, tokenizer, dev_recs, image_dir, preprocess_val, device, cfg))
            log.info("epoch %d dev: %s", epoch + 1,
                     "  ".join(f"{k}={100 * v:.2f}" for k, v in entry.items() if "R@" in k))
            track({"epoch": epoch + 1, **{f"dev/{k}": v for k, v in entry.items() if "/" in k}},
                  step=state["step"])
        state["history"].append(entry)
        if not dev_recs or state["best"] is None or entry[select] > state["best"][select]:
            state["best"] = entry
            _save_checkpoint(run_dir, work, "best.pt", {"adapter": lora.adapter_state_dict(model)})
        state["train_seconds"] += time.time() - started
        started = time.time()
        checkpoint()

    # ---- export --------------------------------------------------------------
    best = _load_checkpoint(run_dir, work, "best.pt")
    if best is not None:
        lora.load_adapter_state_dict(model, best["adapter"])
    meta = {"model": cfg.model, "rank": cfg.lora_rank, "alpha": cfg.lora_alpha,
            "targets": list(cfg.targets()), "towers": list(cfg.towers()), "run_name": cfg.run_name,
            "best_epoch": (state["best"] or {}).get("epoch")}
    adapter_path = work / "adapter.pt"
    torch.save({"adapter": lora.adapter_state_dict(model), "meta": meta}, adapter_path)
    merged_path = work / "merged.pt"
    torch.save(lora.merged_state_dict(model, gain=1.0), merged_path)
    merged_uri = storage.upload(merged_path, storage.join(run_dir, "merged.pt"))
    adapter_uri = storage.upload(adapter_path, storage.join(run_dir, "adapter.pt"))
    summary = {
        "run_name": cfg.run_name, "run_dir": run_dir, "config": dataclasses.asdict(cfg), **facts,
        "baseline_dev": state["baseline"], "history": state["history"], "best": state["best"],
        "select_metric": select, "restarts": state["restarts"],
        "train_seconds": round(state["train_seconds"], 1),
        "merged": merged_uri, "merged_sha256": storage.sha256_file(merged_path),
        "adapter": adapter_uri, "adapter_sha256": storage.sha256_file(adapter_path),
    }
    storage.write_json(storage.join(run_dir, "summary.json"), summary)
    if not state["done"]:
        state["done"] = True
        checkpoint()
    log.info("best epoch %s; merged weights at %s", meta["best_epoch"], merged_uri)
    if state["baseline"] and state["best"]:
        log.info("dev %s: %.2f (zero-shot) -> %.2f (fine-tuned)", select,
                 100 * state["baseline"][select], 100 * state["best"][select])

    if tracker is not None:
        import wandb

        tracker.summary.update({
            "best_epoch": meta["best_epoch"], "merged": merged_uri, "adapter": adapter_uri,
            "merged_sha256": summary["merged_sha256"], "train_seconds": summary["train_seconds"],
            "restarts": state["restarts"],
            **{f"best/{k}": v for k, v in (state["best"] or {}).items() if "/" in k},
            **{f"baseline/{k}": v for k, v in (state["baseline"] or {}).items()}})
        artifact = wandb.Artifact(f"{_run_id(cfg.run_name)}-adapter", type="model",
                                  metadata={**meta, "merged": merged_uri,
                                            "merged_sha256": summary["merged_sha256"]})
        artifact.add_file(str(adapter_path))
        tracker.log_artifact(artifact)
        tracker.finish()

    if cfg.final_eval:
        from . import evaluate

        summary["eval"] = evaluate.run(run_dir, cfg.manifests(), gains=cfg.gains(), cache_dir=cfg.eval_cache,
                                       work_dir=cfg.cache_dir, limit=cfg.eval_limit, wandb=cfg.wandb,
                                       wandb_project=cfg.wandb_project, wandb_entity=cfg.wandb_entity,
                                       builder=builder)
    return summary


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, stream=sys.stdout,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    storage.quiet_libraries()
    run(load_config(argv))
    return 0


if __name__ == "__main__":
    sys.exit(main())
