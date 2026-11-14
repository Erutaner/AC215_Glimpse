"""Glimpse model pipeline on Vertex AI Pipelines (Kubeflow Pipelines v2).

    validate-data -> finetune -> evaluate -> decide --(better)--> build-index -> [deploy]

1. validate-data  checks the saved TextCaps split, the training pack and the
                  COCO Karpathy 5K manifest exist, and records their sizes and
                  hashes (the data version of the run).
2. finetune       LoRA fine-tuning: Ji's training image (src/model-finetune)
                  as a Vertex AI custom job on a Spot T4.
3. evaluate       the same image in evaluation mode: Wendy's glimpse-eval
                  scores the new weights and the pretrained model on TextCaps
                  development and COCO Karpathy 5K.
4. decide         the validation gate. The candidate is promoted only if its
                  TextCaps development Recall@5 beats the production model by at
                  least `min_gain` points and COCO Recall@5 drops by no more than
                  `max_coco_drop` points.
5. build-index    (promoted only) embeds the photo collection with the new
                  model and writes a search index bundle (src/search-service).
6. deploy         (promoted and deploy=True) points the Cloud Run search
                  service at the new bundle.

Usage (from src/ml-workflow, after `gcloud auth application-default login`):

    uv run python pipeline.py compile                 # writes glimpse_pipeline.json
    uv run python pipeline.py run --smoke             # small, fast run (~30-40 min)
    uv run python pipeline.py run --run-name ms3-pipeline-full --epochs 5

Runs appear in the console under Vertex AI > Pipelines.

No `from __future__ import annotations` here: KFP reads the component type hints at import time.
"""


import argparse
import json
import time
from pathlib import Path

from kfp import compiler, dsl
from kfp.dsl import Metrics, Output

PROJECT = "glimpse-512102"
REGION = "us-central1"
BUCKET = "gs://glimpse-512102-data"
REGISTRY = f"{REGION}-docker.pkg.dev/{PROJECT}/glimpse"
SERVICE_ACCOUNT = f"glimpse-dev@{PROJECT}.iam.gserviceaccount.com"
PIPELINE_ROOT = f"{BUCKET}/pipelines"

# Images. The training image is the latest one Ji pushed (it ran the official validation scoring).
FINETUNE_IMAGE = (f"{REGISTRY}/model-finetune@sha256:"
                  "a813bf0e96dc4ec2c654855bf811899518e9a3ddbdb00a8b99631bbfc875eab6")
INDEXER_IMAGE = f"{REGISTRY}/search-indexer:ms3"
GCLOUD_IMAGE = "gcr.io/google.com/cloudsdktool/google-cloud-cli:slim"

SPLITS = f"{BUCKET}/datasets/textcaps/splits/ms3_seed42_58e3cac9/gcs"
TRAIN_MANIFEST = f"{SPLITS}/train.jsonl"
DEV_MANIFEST = f"{SPLITS}/development.jsonl"
TRAIN_PACK = f"{BUCKET}/datasets/packs/textcaps_train_336.tar"
COCO_MANIFEST = f"{BUCKET}/datasets/manifests/coco_karpathy5k_test.jsonl"
TEXTCAPS_VAL_MANIFEST = f"{BUCKET}/datasets/manifests/textcaps_val.jsonl"
PRODUCTION_RUN = "ms3-siglip-b16-r64"

GPU = {"machine_type": "n1-standard-8", "accelerator_type": "NVIDIA_TESLA_T4", "accelerator_count": 1,
       "boot_disk_type": "pd-ssd", "boot_disk_size_gb": 100, "strategy": "SPOT",
       "service_account": SERVICE_ACCOUNT}


# ------------------------------------------------------------------ components

@dsl.component(base_image="python:3.12-slim", packages_to_install=["google-cloud-storage>=2.18"])
def validate_data(train_manifest: str, dev_manifest: str, train_pack: str, coco_manifest: str,
                  metrics: Output[Metrics]) -> str:
    """Fail early if an input is missing; return the data version of this run as JSON."""
    import hashlib
    import json

    from google.cloud import storage

    client = storage.Client()

    def blob(uri: str):
        bucket, _, key = uri[len("gs://"):].partition("/")
        b = client.bucket(bucket).get_blob(key)
        if b is None:
            raise FileNotFoundError(uri)
        return b

    version = {}
    for name, uri in {"train": train_manifest, "development": dev_manifest, "coco_karpathy5k": coco_manifest}.items():
        data = blob(uri).download_as_bytes()
        lines = [ln for ln in data.decode("utf-8").splitlines() if ln.strip()]
        first = json.loads(lines[0])
        if "image" not in first or not first.get("captions"):
            raise ValueError(f"{uri}: not a glimpse-eval manifest (needs image and captions)")
        version[name] = {"uri": uri, "images": len(lines), "sha256": hashlib.sha256(data).hexdigest()}
        metrics.log_metric(f"{name}_images", len(lines))
    pack = blob(train_pack)
    version["train_pack"] = {"uri": train_pack, "bytes": pack.size, "md5": pack.md5_hash}
    metrics.log_metric("train_pack_mb", round(pack.size / 1e6, 1))
    print(json.dumps(version, indent=2))
    return json.dumps(version)


@dsl.container_component
def finetune(run_name: str, model: str, epochs: int, limit: int, batch_size: int, lora_rank: int, lora_alpha: int):
    return dsl.ContainerSpec(
        image=FINETUNE_IMAGE,
        command=["python", "-m", "app.train"],
        args=["--run-name", run_name, "--config", "configs/textcaps_lora.yaml", "--model", model,
              "--epochs", epochs, "--limit", limit, "--batch-size", batch_size,
              "--lora-rank", lora_rank, "--lora-alpha", lora_alpha, "--num-workers", "8", "--require-gpu"],
    )


@dsl.container_component
def evaluate(run_dir: str, manifests: str):
    return dsl.ContainerSpec(
        image=FINETUNE_IMAGE,
        command=["python", "-m", "app.evaluate"],
        args=["--run-dir", run_dir, "--manifests", manifests],
    )


@dsl.component(base_image="python:3.12-slim", packages_to_install=["google-cloud-storage>=2.18"])
def decide(run_dir: str, production_run_dir: str, min_gain: float, max_coco_drop: float,
           metrics: Output[Metrics]) -> bool:
    """The validation gate: promote only a model that is better where it matters
    (TextCaps development) and no worse elsewhere (COCO)."""
    import json

    from google.cloud import storage

    client = storage.Client()

    def read(uri: str) -> dict:
        bucket, _, key = uri[len("gs://"):].partition("/")
        return json.loads(client.bucket(bucket).blob(key).download_as_text())

    def r5(run_dir: str, label: str, dataset: str) -> float:
        report = read(f"{run_dir.rstrip('/')}/eval/{label}__{dataset}.json")
        return 100 * report["t2i"]["R@5"]["value"]

    run_dir = run_dir.rstrip("/")
    run = run_dir.rsplit("/", 1)[-1]
    summary = read(f"{run_dir}/summary.json")
    if production_run_dir:
        ref_dir, ref_label = production_run_dir.rstrip("/"), production_run_dir.rstrip("/").rsplit("/", 1)[-1]
        reference = f"production model {ref_label}"
    else:  # no production model yet: compare with the pretrained model scored in the same evaluation
        ref_dir, ref_label = run_dir, summary["config"]["model"]
        reference = f"pretrained {ref_label}"

    cand_dev, cand_coco = r5(run_dir, run, "textcaps_dev"), r5(run_dir, run, "coco_karpathy5k_test")
    ref_dev, ref_coco = r5(ref_dir, ref_label, "textcaps_dev"), r5(ref_dir, ref_label, "coco_karpathy5k_test")
    gain, coco_change = cand_dev - ref_dev, cand_coco - ref_coco
    promote = gain >= min_gain and coco_change >= -max_coco_drop

    for key, value in {"candidate_textcaps_dev_R@5": cand_dev, "reference_textcaps_dev_R@5": ref_dev,
                       "candidate_coco_R@5": cand_coco, "reference_coco_R@5": ref_coco,
                       "textcaps_dev_gain": gain, "coco_change": coco_change, "promote": float(promote)}.items():
        metrics.log_metric(key, round(value, 3))
    print(f"candidate {run} vs {reference}: TextCaps dev R@5 {cand_dev:.2f} vs {ref_dev:.2f} ({gain:+.2f}, "
          f"need >= {min_gain:+.2f}); COCO R@5 {cand_coco:.2f} vs {ref_coco:.2f} ({coco_change:+.2f}, "
          f"need >= {-max_coco_drop:+.2f}) -> {'PROMOTE' if promote else 'KEEP CURRENT MODEL'}")
    return promote


@dsl.container_component
def build_index(checkpoint: str, model: str, out: str, limit: int, textcaps_train: str, textcaps_dev: str,
                textcaps_val: str, coco: str):
    # Manifests arrive already as NAME=URI: this component runs through the custom-job
    # wrapper (_gpu_job), which does not resolve dsl.ConcatPlaceholder and would pass
    # the literal '{"Concat": [...]}' text to the job.
    return dsl.ContainerSpec(
        image=INDEXER_IMAGE,
        command=["python", "-m", "search_service.build_index"],
        args=["--checkpoint", checkpoint, "--model", model, "--out", out, "--limit", limit,
              "--manifest", textcaps_train,
              "--manifest", textcaps_dev,
              "--manifest", textcaps_val,
              "--manifest", coco,
              "--eval-sources", "textcaps_dev,textcaps_val,coco_karpathy5k",
              "--batch-size", "256", "--workers", "32"],
    )


@dsl.container_component
def deploy(service: str, region: str, project: str, index_uri: str):
    return dsl.ContainerSpec(
        image=GCLOUD_IMAGE,
        command=["gcloud", "run", "services", "update"],
        args=[service, "--region", region, "--project", project,
              "--update-env-vars", dsl.ConcatPlaceholder(["INDEX_URI=", index_uri])],
    )


# Small helpers that turn the run name into GCS paths inside the graph.
@dsl.component(base_image="python:3.12-slim")
def run_dir_of(run_name: str) -> str:
    return f"gs://glimpse-512102-data/runs/{run_name}"


@dsl.component(base_image="python:3.12-slim")
def merged_of(run_dir: str) -> str:
    return f"{run_dir.rstrip('/')}/merged.pt"


@dsl.component(base_image="python:3.12-slim")
def index_uri_of(run_name: str) -> str:
    return f"gs://glimpse-512102-data/indexes/{run_name}"


def _gpu_job(component, name: str, timeout: str):
    from google_cloud_pipeline_components.v1.custom_job import create_custom_training_job_from_component

    return create_custom_training_job_from_component(component, display_name=name, timeout=timeout, **GPU)


# -------------------------------------------------------------------- pipeline

@dsl.pipeline(name="glimpse-finetune-evaluate-index", pipeline_root=PIPELINE_ROOT,
              description="Fine-tune the retrieval model, evaluate it, and rebuild the search index "
                          "only if it beats the production model.")
def glimpse_pipeline(
    run_name: str,
    model: str = "siglip-vit-b16",
    epochs: int = 5,
    limit: int = 0,
    batch_size: int = 128,
    lora_rank: int = 64,
    lora_alpha: int = 128,
    production_run_dir: str = f"{BUCKET}/runs/{PRODUCTION_RUN}",
    min_gain: float = 0.0,
    max_coco_drop: float = 0.5,
    index_limit: int = 0,
    deploy_service: bool = False,
    service: str = "glimpse-search",
):
    data = validate_data(train_manifest=TRAIN_MANIFEST, dev_manifest=DEV_MANIFEST, train_pack=TRAIN_PACK,
                         coco_manifest=COCO_MANIFEST).set_display_name("validate-data")

    train = _gpu_job(finetune, "finetune", "21600s")(
        project=PROJECT, location=REGION, run_name=run_name, model=model, epochs=epochs, limit=limit,
        batch_size=batch_size, lora_rank=lora_rank, lora_alpha=lora_alpha,
    ).set_display_name("finetune").after(data)

    candidate = run_dir_of(run_name=run_name).set_display_name("run-dir")

    scored = _gpu_job(evaluate, "evaluate", "10800s")(
        project=PROJECT, location=REGION, run_dir=candidate.output,
        manifests=f"textcaps_dev={DEV_MANIFEST},coco_karpathy5k_test={COCO_MANIFEST}",
    ).set_display_name("evaluate").after(train)

    gate = decide(run_dir=candidate.output, production_run_dir=production_run_dir, min_gain=min_gain,
                  max_coco_drop=max_coco_drop).set_display_name("decide").after(scored)
    gate.set_caching_options(False)

    with dsl.If(gate.outputs["Output"] == True, name="promoted"):  # noqa: E712 (KFP condition syntax)
        index_uri = index_uri_of(run_name=run_name).set_display_name("index-uri")
        index = _gpu_job(build_index, "build-index", "7200s")(
            project=PROJECT, location=REGION, checkpoint=merged_of(run_dir=candidate.output).output, model=model,
            out=index_uri.output, limit=index_limit, textcaps_train=f"textcaps_train={TRAIN_MANIFEST}",
            textcaps_dev=f"textcaps_dev={DEV_MANIFEST}", textcaps_val=f"textcaps_val={TEXTCAPS_VAL_MANIFEST}",
            coco=f"coco_karpathy5k={COCO_MANIFEST}",
        ).set_display_name("build-index")
        with dsl.If(deploy_service == True, name="auto-deploy"):  # noqa: E712
            deploy(service=service, region=REGION, project=PROJECT,
                   index_uri=index_uri.output).set_display_name("deploy").after(index)


# ------------------------------------------------------------------------- CLI

SMOKE = {"epochs": 1, "limit": 2000, "index_limit": 300, "production_run_dir": "", "batch_size": 128,
         "lora_rank": 16, "lora_alpha": 32}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("compile", help="write the pipeline spec")
    r = sub.add_parser("run", help="compile and submit a run to Vertex AI Pipelines")
    r.add_argument("--run-name", default="", help="names the training run, its weights and its index")
    r.add_argument("--smoke", action="store_true",
                   help="1 epoch on 2,000 images, compared with the pretrained model, 300 photos per index set")
    r.add_argument("--epochs", type=int)
    r.add_argument("--limit", type=int)
    r.add_argument("--index-limit", type=int)
    r.add_argument("--production-run-dir", help="'' compares with the pretrained model")
    r.add_argument("--min-gain", type=float)
    r.add_argument("--max-coco-drop", type=float)
    r.add_argument("--deploy", action="store_true", help="point Cloud Run at the new index if promoted")
    r.add_argument("--no-wait", action="store_true", help="return after submitting")
    p.add_argument("--spec", default=str(Path(__file__).with_name("glimpse_pipeline.json")))
    args = p.parse_args(argv)

    if args.cmd == "run" and args.smoke and args.deploy:
        p.error("--smoke cannot be combined with --deploy; smoke runs must not replace production")

    compiler.Compiler().compile(glimpse_pipeline, args.spec)
    print(f"compiled {args.spec}")
    if args.cmd == "compile":
        return 0

    from google.cloud import aiplatform

    params = dict(SMOKE) if args.smoke else {}
    for key in ("epochs", "limit", "index_limit", "production_run_dir", "min_gain", "max_coco_drop"):
        value = getattr(args, key)
        if value is not None:
            params[key] = value
    params["run_name"] = args.run_name or f"pipe-{'smoke' if args.smoke else 'run'}-{time.strftime('%Y%m%d-%H%M%S')}"
    params["deploy_service"] = bool(args.deploy)
    print(json.dumps(params, indent=2))

    aiplatform.init(project=PROJECT, location=REGION, staging_bucket=f"{BUCKET}/pipelines/staging")
    job = aiplatform.PipelineJob(display_name=params["run_name"], template_path=args.spec,
                                 pipeline_root=PIPELINE_ROOT, parameter_values=params, enable_caching=False)
    job.submit(service_account=SERVICE_ACCOUNT)
    print(f"console: https://console.cloud.google.com/vertex-ai/pipelines/locations/{REGION}/runs/"
          f"{job.resource_name.rsplit('/', 1)[-1]}?project={PROJECT}")
    if not args.no_wait:
        job.wait()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

