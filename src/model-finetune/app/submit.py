"""Submit the fine-tuning job to Vertex AI custom training.

    python -m app.submit --image us-central1-docker.pkg.dev/glimpse-512102/glimpse/model-finetune:TAG \
        --run-name textcaps-lora-b32 --wandb-key-file ~/secrets/wandb-key.txt \
        -- --config configs/textcaps_lora.yaml --wandb --final-eval

Everything after `--` is passed to `python -m app.train` inside the container.
With `--module app.evaluate` the job scores a finished run instead of training:

    python -m app.submit --image ... --run-name eval-official-val --module app.evaluate \
        -- --run-dir gs://glimpse-512102-data/runs/ms3-siglip-b16-r16 --wandb \
           --manifests textcaps_val=gs://glimpse-512102-data/datasets/manifests/textcaps_val.jsonl

The job runs on one Spot T4 by default. Spot capacity is discounted and is the
only GPU quota this project has; the price is that the VM can be taken away.
Vertex AI then restarts the job (up to six times) and the trainer continues
from its last checkpoint, because the run name, and so the checkpoint folder
and the W&B run id, stay the same.

This module uses the standard library and the gcloud CLI only. The W&B key is
read from a file or the environment, sent as an environment variable of the
job, and never printed or written to the repository.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

PROJECT = "glimpse-512102"
REGION = "us-central1"


def git_sha() -> str:
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True).stdout.strip()
        return sha + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return ""


def read_wandb_key(key_file: str | None) -> str:
    if key_file:
        return Path(key_file).expanduser().read_text(encoding="utf-8").strip()
    return os.environ.get("WANDB_API_KEY", "").strip()


def job_spec(image: str, run_name: str, trainer_args: list[str], machine: str = "n1-standard-8",
             accelerator: str = "NVIDIA_TESLA_T4", accelerator_count: int = 1, spot: bool = True,
             disk_gb: int = 100, timeout_hours: float = 6.0, wandb_key: str = "",
             service_account: str = "", sha: str = "", module: str = "app.train") -> dict:
    training = module == "app.train"
    if training and "--run-name" in trainer_args:
        raise ValueError("pass the run name to app.submit, not after '--'")
    env = [{"name": "GLIMPSE_IMAGE", "value": image}, {"name": "GLIMPSE_GIT_SHA", "value": sha}]
    if wandb_key:
        env.append({"name": "WANDB_API_KEY", "value": wandb_key})
    machine_spec = {"machineType": machine}
    trainer_args = list(trainer_args)
    if accelerator and accelerator_count:
        machine_spec.update({"acceleratorType": accelerator, "acceleratorCount": accelerator_count})
        # A GPU job that silently falls back to the CPU would run for hours on a
        # machine billed for its GPU, so the trainer is told to stop instead.
        if training and "--require-gpu" not in trainer_args and "--no-require-gpu" not in trainer_args:
            trainer_args.append("--require-gpu")
    spec = {
        "workerPoolSpecs": [{
            "machineSpec": machine_spec,
            "replicaCount": 1,
            "diskSpec": {"bootDiskType": "pd-ssd", "bootDiskSizeGb": disk_gb},
            "containerSpec": {
                "imageUri": image,
                "command": ["python", "-m", module],
                "args": ["--run-name", run_name, *trainer_args] if training else trainer_args,
                "env": env,
            },
        }],
        "scheduling": {"strategy": "SPOT" if spot else "STANDARD",
                       "timeout": f"{int(timeout_hours * 3600)}s"},
    }
    if service_account:
        spec["serviceAccount"] = service_account
    return spec


def redacted(spec: dict) -> dict:
    clone = json.loads(json.dumps(spec))
    for pool in clone["workerPoolSpecs"]:
        for item in pool["containerSpec"]["env"]:
            if item["name"] == "WANDB_API_KEY":
                item["value"] = "***"
    return clone


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    trainer_args: list[str] = []
    if "--" in argv:
        split = argv.index("--")
        argv, trainer_args = argv[:split], argv[split + 1:]
    p = argparse.ArgumentParser(prog="python -m app.submit", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--image", required=True, help="training image in Artifact Registry")
    p.add_argument("--run-name", required=True, help="also the checkpoint folder and the W&B run id")
    p.add_argument("--module", default="app.train", choices=["app.train", "app.evaluate"],
                   help="what the job runs; with app.evaluate the run name only labels the job")
    p.add_argument("--project", default=PROJECT)
    p.add_argument("--region", default=REGION)
    p.add_argument("--machine", default="n1-standard-8")
    p.add_argument("--accelerator", default="NVIDIA_TESLA_T4", help="'' for a CPU-only job")
    p.add_argument("--accelerator-count", type=int, default=1)
    p.add_argument("--on-demand", action="store_true", help="use a standard VM instead of Spot")
    p.add_argument("--disk-gb", type=int, default=100)
    p.add_argument("--timeout-hours", type=float, default=6.0)
    p.add_argument("--service-account", default="")
    p.add_argument("--wandb-key-file", help="file holding the W&B API key (default: $WANDB_API_KEY)")
    p.add_argument("--dry-run", action="store_true", help="print the job spec and stop")
    args = p.parse_args(argv)

    key = read_wandb_key(args.wandb_key_file)
    if "--wandb" in trainer_args and not key:
        p.error("--wandb needs a key: pass --wandb-key-file or set WANDB_API_KEY")
    spec = job_spec(args.image, args.run_name, trainer_args, machine=args.machine,
                    accelerator=args.accelerator, accelerator_count=args.accelerator_count,
                    spot=not args.on_demand, disk_gb=args.disk_gb, timeout_hours=args.timeout_hours,
                    wandb_key=key, service_account=args.service_account, sha=git_sha(),
                    module=args.module)
    print(json.dumps(redacted(spec), indent=2))
    if args.dry_run:
        return 0

    # JSON is valid YAML, which is what `--config` expects. The file holds the
    # key, so it lives in a private temporary folder and is deleted right away.
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "job.json"
        path.write_text(json.dumps(spec), encoding="utf-8")
        gcloud = "gcloud.cmd" if os.name == "nt" else "gcloud"
        result = subprocess.run([gcloud, "ai", "custom-jobs", "create", f"--project={args.project}",
                                 f"--region={args.region}", f"--display-name={args.run_name}",
                                 f"--config={path}", "--format=value(name)"],
                                capture_output=True, text=True)
    if result.returncode != 0:
        print(result.stderr, file=sys.stderr)
        return result.returncode
    name = result.stdout.strip().splitlines()[-1]
    job_id = name.rsplit("/", 1)[-1]
    print(f"\nsubmitted {name}")
    print(f"console: https://console.cloud.google.com/vertex-ai/locations/{args.region}/training/"
          f"{job_id}?project={args.project}")
    print(f"logs:    gcloud ai custom-jobs stream-logs {name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
