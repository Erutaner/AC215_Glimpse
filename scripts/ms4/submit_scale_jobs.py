"""Submit the Milestone 4 scale jobs to Vertex AI (standard library + the gcloud CLI).

    # embed one imported COCO 2017 split, in shards of 40,000 photos (one job per shard)
    python scripts/ms4/submit_scale_jobs.py parts --split train2017

    # merge the shards into the 30k collection, measure, write the grown bundle
    python scripts/ms4/submit_scale_jobs.py scale --name ms4-siglip-b16-r64-312k --ef-search-serve 2048

    # measure other index settings on the finished bundle (writes a report, no bundle)
    python scripts/ms4/submit_scale_jobs.py sweep --bundle ms4-siglip-b16-r64-312k --name m64 \
        --m 64 --ef-construction 400 --ef-search 256,512,1024,2048,4096

    # load the bundle with the deployed search-service image and answer real captions
    python scripts/ms4/submit_scale_jobs.py check --bundle ms4-siglip-b16-r64-312k

`parts` uses the Milestone 3 batch image unchanged, so the new photos are
embedded exactly like the 30,119 already in the collection. A shard is a slice
of the split's manifest; shards keep a preempted Spot job from losing more than
one slice, and two shards can run side by side on the T4 and the V100 quota.
`scale` and `sweep` run `search_service.scale` in the image that carries that
module; a sweep's report lands in <bundle>/sweeps/<name>/. `check` runs
check_bundle_in_service.py inside the image that is deployed on Cloud Run and
prints one JSON line (CHECK_RESULT ...) to the job's log.

Add --dry-run to print the job specs without submitting anything.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

PROJECT = "glimpse-512102"
REGION = "us-central1"
BUCKET = "gs://glimpse-512102-data"
REGISTRY = f"{REGION}-docker.pkg.dev/{PROJECT}/glimpse"
SERVICE_ACCOUNT = f"glimpse-dev@{PROJECT}.iam.gserviceaccount.com"
# The image that built the 30k bundle in Milestone 3 (search-indexer:ms3).
EMBED_IMAGE = f"{REGISTRY}/search-indexer@sha256:696d91bf65c48546e4fd166be0760904881176ff28702dc782d641e50814d08a"
SCALE_IMAGE = f"{REGISTRY}/search-indexer:ms4-scale"
# The image behind the Cloud Run service glimpse-search (search-service:ms3).
SERVICE_IMAGE = f"{REGISTRY}/search-service@sha256:7823f53a2ec43a7dad9a76bacb0cd38d7e7592f7973de2613fbce8744f6481cc"
CHECKPOINT = f"{BUCKET}/runs/ms3-siglip-b16-r64/merged.pt"
BASE_BUNDLE = f"{BUCKET}/indexes/ms3-siglip-b16-r64-30k"
MANIFESTS = f"{BUCKET}/datasets/manifests/ms4"
PARTS = f"{BUCKET}/indexes/ms4-parts"
SPLITS = f"{BUCKET}/datasets/textcaps/splits/ms3_seed42_58e3cac9/gcs"
QUERIES = {
    "textcaps_dev": f"{SPLITS}/development.jsonl",
    "textcaps_val": f"{BUCKET}/datasets/manifests/textcaps_val.jsonl",
    "coco_karpathy5k": f"{BUCKET}/datasets/manifests/coco_karpathy5k_test.jsonl",
}
GCLOUD = "gcloud.cmd" if sys.platform == "win32" else "gcloud"


def git_sha() -> str:
    if os.environ.get("GLIMPSE_GIT_SHA"):        # set when the script runs outside a checkout
        return os.environ["GLIMPSE_GIT_SHA"]
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def pinned(image: str) -> str:
    """repo/name:tag -> repo/name@sha256:..., so the job and its record name one exact image."""
    if "@" in image:
        return image
    out = subprocess.run([GCLOUD, "artifacts", "docker", "images", "describe", image,
                          "--format=value(image_summary.digest)"], capture_output=True, text=True)
    digest = out.stdout.strip().splitlines()[-1] if out.returncode == 0 and out.stdout.strip() else ""
    return f"{image.rsplit(':', 1)[0]}@{digest}" if digest.startswith("sha256:") else image


def public(uri: str) -> str:
    return "https://storage.googleapis.com/" + uri[len("gs://"):]


def job_spec(image: str, args: list[str], accelerator: str, command: list[str] | None = None,
             timeout: str = "7200s", machine_type: str = "n1-standard-8") -> dict:
    container = {"imageUri": image, "args": args,
                 "env": [{"name": "GLIMPSE_IMAGE", "value": image}, {"name": "GLIMPSE_GIT_SHA", "value": git_sha()},
                         {"name": "GLIMPSE_MACHINE", "value": machine_type}]}
    if command:
        container["command"] = command
    machine = {"machineType": machine_type}
    if accelerator.lower() != "none":            # the scale study itself only needs the GPU to encode captions
        machine.update(acceleratorType=accelerator, acceleratorCount=1)
    return {
        "workerPoolSpecs": [{
            "machineSpec": machine,
            "replicaCount": 1,
            "diskSpec": {"bootDiskType": "pd-ssd", "bootDiskSizeGb": 100},
            "containerSpec": container,
        }],
        "scheduling": {"strategy": "SPOT", "timeout": timeout},
        "serviceAccount": SERVICE_ACCOUNT,
    }


def submit(name: str, spec: dict, dry_run: bool) -> str:
    if dry_run:
        print(f"--- {name}\n{json.dumps(spec, indent=2)}")
        return ""
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "job.json"
        path.write_text(json.dumps(spec), encoding="utf-8")
        out = subprocess.run([GCLOUD, "ai", "custom-jobs", "create", f"--project={PROJECT}", f"--region={REGION}",
                              f"--display-name={name}", f"--config={path}", "--format=value(name)"],
                             capture_output=True, text=True)
    if out.returncode != 0:
        raise SystemExit(out.stderr)
    job = out.stdout.strip().splitlines()[-1]
    print(f"submitted {name}: {job}")
    return job


def cmd_parts(args: argparse.Namespace) -> None:
    source = f"coco2017_{args.split}"
    with urllib.request.urlopen(public(f"{MANIFESTS}/{source}.jsonl"), timeout=120) as r:
        lines = [ln for ln in r.read().decode("utf-8").splitlines() if ln.strip()]
    shards = [lines[s:s + args.shard_size] for s in range(0, len(lines), args.shard_size)]
    print(f"{source}: {len(lines)} photos in {len(shards)} shard(s)")
    wanted = set(args.only) if args.only else None
    with tempfile.TemporaryDirectory() as folder:
        for n, shard in enumerate(shards):
            name = f"{source}.part{n:02d}"
            if wanted is not None and n not in wanted:
                continue
            uri = f"{MANIFESTS}/shards/{name}.jsonl"
            if not args.dry_run:
                local = Path(folder) / f"{name}.jsonl"
                local.write_text("\n".join(shard) + "\n", encoding="utf-8", newline="\n")
                subprocess.run([GCLOUD, "storage", "cp", "--quiet", str(local), uri], check=True,
                               capture_output=True)
            accelerator = args.accelerators[n % len(args.accelerators)]
            spec = job_spec(EMBED_IMAGE, [
                f"--checkpoint={CHECKPOINT}", "--model=siglip-vit-b16", f"--manifest={source}={uri}",
                f"--out={PARTS}/{name}", "--batch-size=256", "--workers=32"], accelerator)
            submit(f"ms4-embed-{name.replace('.', '-').replace('_', '-')}", spec, args.dry_run)
            print(f"  {name}: {len(shard)} photos on {accelerator} -> {PARTS}/{name}")


def cmd_scale(args: argparse.Namespace) -> None:
    listing = subprocess.run([GCLOUD, "storage", "ls", f"{PARTS}/*/bundle.json"], capture_output=True, text=True)
    parts = sorted(line.rsplit("/", 1)[0] for line in listing.stdout.split() if line.endswith("bundle.json"))
    order = {"val2017": 0, "train2017": 1, "unlabeled2017": 2, "test2017": 3}
    parts.sort(key=lambda uri: (order.get(uri.rsplit("/", 1)[-1].split(".")[0].replace("coco2017_", ""), 9), uri))
    if not parts:
        raise SystemExit(f"no finished part under {PARTS}")
    print("parts, in merge order:")
    for uri in parts:
        print("  " + uri)
    job_args = [f"--base={BASE_BUNDLE}"] + [f"--part={uri}" for uri in parts] + \
               [f"--queries={name}={uri}" for name, uri in QUERIES.items()] + \
               [f"--sizes={args.sizes}", f"--out={BUCKET}/indexes/{args.name}", f"--growth-batch={args.growth_batch}",
                f"--ef-search={args.ef_search}"]
    if args.ef_search_serve:
        job_args.append(f"--ef-search-serve={args.ef_search_serve}")
    spec = job_spec(pinned(SCALE_IMAGE), job_args, args.accelerators[0],
                    command=["python", "-m", "search_service.scale"])
    submit(f"ms4-scale-{args.name}", spec, args.dry_run)


def cmd_sweep(args: argparse.Namespace) -> None:
    bundle = f"{BUCKET}/indexes/{args.bundle}"
    job_args = [f"--base={bundle}"] + [f"--queries={name}={uri}" for name, uri in QUERIES.items()] +                ["--sizes=0", f"--ef-search={args.ef_search}", "--growth-batch=0", "--report-only",
                f"--out={bundle}/sweeps/{args.name}"]
    if args.m:
        job_args.append(f"--m={args.m}")
    if args.ef_construction:
        job_args.append(f"--ef-construction={args.ef_construction}")
    spec = job_spec(pinned(SCALE_IMAGE), job_args, args.accelerators[0],
                    command=["python", "-m", "search_service.scale"])
    submit(f"ms4-sweep-{args.bundle}-{args.name}", spec, args.dry_run)


def cmd_check(args: argparse.Namespace) -> None:
    code = (Path(__file__).parent / "check_bundle_in_service.py").read_text(encoding="utf-8")
    spec = job_spec(args.image, [f"{BUCKET}/indexes/{args.bundle}", f"{args.queries}={QUERIES[args.queries]}",
                                 str(args.captions)], "none", command=["python", "-c", code],
                    machine_type="n1-standard-4")
    submit(f"ms4-check-{args.bundle}", spec, args.dry_run)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("parts", "scale", "sweep", "check"):
        s = sub.add_parser(name)
        s.add_argument("--accelerators", default="NVIDIA_TESLA_T4",
                       type=lambda v: [x for x in v.split(",") if x],
                       help="comma-separated; shards alternate. 'none' runs on the CPUs alone")
        s.add_argument("--dry-run", action="store_true")
    sub.choices["parts"].add_argument("--split", required=True,
                                      choices=["val2017", "train2017", "unlabeled2017", "test2017"])
    sub.choices["parts"].add_argument("--shard-size", type=int, default=40000)
    sub.choices["parts"].add_argument("--only", type=int, nargs="*", help="shard numbers to submit (default: all)")
    sub.choices["scale"].add_argument("--name", required=True, help="name of the bundle to write")
    sub.choices["scale"].add_argument("--sizes", default="100000,200000,0")
    sub.choices["scale"].add_argument("--growth-batch", type=int, default=10000)
    sub.choices["scale"].add_argument("--ef-search", default="16,32,64,128,256,512,1024,2048,4096")
    sub.choices["scale"].add_argument("--ef-search-serve", type=int, default=0,
                                      help="efSearch written into the bundle for the service (default: the base's)")
    sub.choices["sweep"].add_argument("--bundle", required=True, help="finished bundle to measure")
    sub.choices["sweep"].add_argument("--name", required=True, help="name of this sweep, e.g. m64")
    sub.choices["sweep"].add_argument("--m", type=int, default=0, help="HNSW M (default: the bundle's)")
    sub.choices["sweep"].add_argument("--ef-construction", type=int, default=0)
    sub.choices["sweep"].add_argument("--ef-search", default="256,512,1024,2048,4096")
    sub.choices["check"].add_argument("--bundle", required=True, help="bundle to load")
    sub.choices["check"].add_argument("--image", default=SERVICE_IMAGE, help="search-service image to load it with")
    sub.choices["check"].add_argument("--queries", default="textcaps_val", choices=sorted(QUERIES))
    sub.choices["check"].add_argument("--captions", type=int, default=200)
    args = p.parse_args()
    {"parts": cmd_parts, "scale": cmd_scale, "sweep": cmd_sweep, "check": cmd_check}[args.cmd](args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
