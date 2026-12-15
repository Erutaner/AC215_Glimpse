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
6. promote-to-gke (promoted and deploy=True) points the search service on the
                  GKE cluster at the new bundle, waits until the new pod serves
                  it, and restores the previous bundle if it does not come up.

The training data and training image are pinned in training_inputs.json; a change
to that file pushed to main starts a run (.github/workflows/retrain.yml).

Usage (from src/ml-workflow, after `gcloud auth application-default login`):

    uv run python pipeline.py compile                 # writes glimpse_pipeline.json
    uv run python pipeline.py run --smoke             # small, fast run (~30-40 min)
    uv run python pipeline.py run --run-name ms3-pipeline-full --epochs 5
    uv run python pipeline.py promote --status        # which bundle GKE serves
    uv run python pipeline.py promote <run-name|URI>  # promote an existing bundle by hand
    uv run python pipeline.py promote --rollback      # back to the bundle served before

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

# The serving side: the GKE cluster from src/deployment/gke (env.sh). The search service
# reads the bundle URI from the ConfigMap `search-index`, key INDEX_URI.
ZONE = "us-central1-a"
CLUSTER = "glimpse"
NAMESPACE = "glimpse"

# What the model is trained on: the training image (Ji's, it ran the official validation
# scoring) and the data version. Kept in a file of its own so that changing it is a
# reviewable commit that starts a retraining run (.github/workflows/retrain.yml).
TRAINING_INPUTS_FILE = Path(__file__).with_name("training_inputs.json")
TRAINING_INPUTS = json.loads(TRAINING_INPUTS_FILE.read_text())
FINETUNE_IMAGE = TRAINING_INPUTS["finetune_image"]
INDEXER_IMAGE = f"{REGISTRY}/search-indexer:ms3"

SPLITS = TRAINING_INPUTS["splits"]
TRAIN_MANIFEST = f"{SPLITS}/train.jsonl"
DEV_MANIFEST = f"{SPLITS}/development.jsonl"
TRAIN_PACK = TRAINING_INPUTS["train_pack"]
COCO_MANIFEST = TRAINING_INPUTS["coco_manifest"]
TEXTCAPS_VAL_MANIFEST = TRAINING_INPUTS["textcaps_val_manifest"]
PRODUCTION_RUN = TRAINING_INPUTS["production_run"]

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
              # CLI flags override the dataset defaults baked into the training image.
              "--train-manifest", TRAIN_MANIFEST, "--dev-manifest", DEV_MANIFEST, "--train-pack", TRAIN_PACK,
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


@dsl.component(base_image="python:3.12-slim", packages_to_install=["google-auth>=2.30", "requests>=2.32"])
def promote_to_gke(index_uri: str, project: str, zone: str, cluster: str, namespace: str,
                   action: str = "promote", timeout_s: int = 900, poll_s: int = 5,
                   start_if_stopped: bool = False) -> str:
    """Point the GKE search service at an index bundle and prove it serves it.

    action="promote": serve `index_uri` (gs:// or https://). action="rollback": serve the
    bundle recorded as PREVIOUS_INDEX_URI. action="status": change nothing, report.

    Same steps as src/deployment/gke/set_index.sh, through the Kubernetes API so it runs in
    a plain Python container: write INDEX_URI (and the old value as PREVIOUS_INDEX_URI) into
    the ConfigMap `search-index`, restart the search-service Deployment, wait until the new
    pod is ready and the old one is gone, then ask the pod which bundle it loaded. The
    Deployment uses maxUnavailable=0, so the old pod answers searches until then. If the new
    bundle does not come up in `timeout_s`, or the pod reports another bundle, the previous
    URI is written back, the Deployment's pod template is put back to the previous revision
    (the old pod was never stopped) and the step fails.

    The cluster is scaled to 0 nodes when nobody uses it. With start_if_stopped the step
    starts it (node pool to 1, as cluster.sh start), promotes, and stops it again whatever
    the outcome; without, a stopped cluster is refused and nothing is changed.
    """
    import base64
    import datetime
    import json
    import tempfile
    import time

    import google.auth
    from google.auth.transport.requests import AuthorizedSession

    def https(uri: str) -> str:
        uri = uri.strip().rstrip("/")
        if uri.startswith("gs://"):  # the bundle bucket is public; the pod downloads over HTTPS
            return "https://storage.googleapis.com/" + uri[len("gs://"):]
        return uri

    def bundle_name(uri: str) -> str:  # build_index names the bundle after its folder
        return uri.rstrip("/").rsplit("/", 1)[-1]

    if action not in ("promote", "rollback", "status"):
        raise ValueError(f"unknown action {action!r}: promote, rollback or status")
    if action == "promote" and not https(index_uri).startswith("https://"):
        raise ValueError(f"index_uri must be gs:// or https://, got {index_uri!r}")

    creds, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/cloud-platform"])
    gcp = AuthorizedSession(creds)
    cluster_url = f"https://container.googleapis.com/v1/projects/{project}/locations/{zone}/clusters/{cluster}"
    r = gcp.get(cluster_url)
    if r.status_code >= 400:
        raise RuntimeError(f"cannot read cluster {cluster} in {zone}: {r.status_code} {r.text[:300]}")
    info = r.json()
    ca = tempfile.NamedTemporaryFile("wb", suffix=".crt", delete=False)
    ca.write(base64.b64decode(info["masterAuth"]["clusterCaCertificate"]))
    ca.close()
    kube = AuthorizedSession(creds)
    kube.verify = ca.name
    base = f"https://{info['endpoint']}"

    def call(method: str, path: str, body: dict | None = None):
        headers = {"Content-Type": "application/merge-patch+json"} if body is not None else {}
        resp = kube.request(method, base + path, data=None if body is None else json.dumps(body),
                            headers=headers, timeout=60)
        if resp.status_code >= 400:
            raise RuntimeError(f"{method} {path}: {resp.status_code} {resp.text[:300]}")
        return resp.json()

    ns = f"/api/v1/namespaces/{namespace}"
    cm_path = f"{ns}/configmaps/search-index"
    deploy_path = f"/apis/apps/v1/namespaces/{namespace}/deployments/search-service"
    restarted = "kubectl.kubernetes.io/restartedAt"

    def ready_nodes() -> int:
        nodes = call("GET", "/api/v1/nodes").get("items", [])
        return sum(any(c.get("type") == "Ready" and c.get("status") == "True"
                       for c in n.get("status", {}).get("conditions", [])) for n in nodes)

    def serving() -> dict:
        body = call("GET", f"{ns}/services/search-service:http/proxy/v1/info")
        return {"index": body["index"]["name"], "photos": body["index"]["photos"],
                "model": body.get("model", {}).get("name", "")}

    def write(uri: str, previous: str):
        call("PATCH", cm_path, {"data": {"INDEX_URI": uri, "PREVIOUS_INDEX_URI": previous}})

    def set_template_stamp(stamp):  # None removes the annotation (merge patch)
        call("PATCH", deploy_path, {"spec": {"template": {"metadata": {"annotations": {restarted: stamp}}}}})

    def rolled_out() -> bool:
        d = call("GET", deploy_path)
        want = d["spec"].get("replicas", 1)
        st = d.get("status", {})
        if (st.get("observedGeneration", 0) < d["metadata"]["generation"] or st.get("updatedReplicas", 0) != want
                or st.get("availableReplicas", 0) != want or st.get("unavailableReplicas", 0)):
            return False
        pods = call("GET", f"{ns}/pods?labelSelector=app%3Dsearch-service").get("items", [])
        live = [p for p in pods if not p["metadata"].get("deletionTimestamp")]
        return len(pods) == len(live) == want  # the replaced pod is gone, so it cannot answer the check

    def wait(seconds: int) -> bool:
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            if rolled_out():
                return True
            time.sleep(poll_s)
        return False

    def set_nodes(count: int):  # the same resize as cluster.sh start / stop
        resp = gcp.post(f"{cluster_url}/nodePools/default-pool:setSize", json={"nodeCount": count}, timeout=60)
        if resp.status_code >= 400:
            raise RuntimeError(f"resizing the node pool to {count}: {resp.status_code} {resp.text[:300]}")

    cm = call("GET", cm_path).get("data", {})
    current, previous = cm.get("INDEX_URI", ""), cm.get("PREVIOUS_INDEX_URI", "")
    def switch(nodes: int) -> str:
        if action == "status":
            report = {"configured": current, "previous": previous, "ready_nodes": nodes,
                      "serving": serving() if nodes else "cluster stopped (0 nodes)"}
            print(json.dumps(report, indent=2))
            return json.dumps(report)
        if nodes == 0:
            raise RuntimeError(f"cluster {cluster} has no ready nodes (it is stopped). Nothing was changed. "
                               "Start it (src/deployment/gke/cluster.sh start), then run "
                               "`python pipeline.py promote <run-name|URI>` from src/ml-workflow.")

        if action == "rollback":
            if not previous:
                raise RuntimeError("no previous index recorded in ConfigMap search-index; nothing to roll back to")
            target = previous
        else:
            target = https(index_uri)

        if target == current:
            now = serving()
            print(f"already configured: {current} -> serving {now}")
            return json.dumps({"index_uri": current, "previous_index_uri": previous, "changed": False, **now})

        old_stamp = call("GET", deploy_path)["spec"]["template"]["metadata"].get("annotations", {}).get(restarted)
        print(f"switching: {current} -> {target}")
        write(target, current)
        set_template_stamp(datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))

        problem = None
        if not wait(timeout_s):
            problem = f"the new bundle did not come up within {timeout_s}s"
        else:
            now = serving()
            if now["index"] != bundle_name(target):
                problem = f"the pod serves {now['index']!r}, expected {bundle_name(target)!r}"
        if problem:
            print(f"{problem}; restoring {current}")
            write(current, previous)
            set_template_stamp(old_stamp)  # the previous pod template: the old ReplicaSet, still running
            wait(timeout_s)
            raise RuntimeError(f"promotion of {target} failed ({problem}); {current} is served again")

        print(f"serving: index={now['index']} photos={now['photos']} model={now['model']}")
        return json.dumps({"index_uri": target, "previous_index_uri": current, "changed": True, **now})

    nodes = ready_nodes()
    if nodes > 0 or not start_if_stopped or action == "status":
        return switch(nodes)
    print(f"cluster {cluster} is stopped; starting it for the promotion (it is stopped again afterwards)")
    set_nodes(1)
    try:
        deadline = time.monotonic() + 1200
        while ready_nodes() == 0 and time.monotonic() < deadline:
            time.sleep(poll_s)
        if not wait(max(0, int(deadline - time.monotonic()))):
            raise RuntimeError("the cluster did not come up within 20 minutes; nothing was changed")
        return switch(ready_nodes())
    finally:
        set_nodes(0)
        print(f"cluster {cluster} stopped again")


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


def bundle_uri(target: str) -> str:
    """A pipeline run name means the bundle that run built; a URI is used as given."""
    if not target or "://" in target:
        return target
    return f"{BUCKET}/indexes/{target}"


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
            # A stopped cluster is started for the switch and stopped again afterwards.
            promote = promote_to_gke(index_uri=index_uri.output, project=PROJECT, zone=ZONE, cluster=CLUSTER,
                                     namespace=NAMESPACE, start_if_stopped=True)
            promote.set_display_name("promote-to-gke").after(index)
            promote.set_caching_options(False)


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
    r.add_argument("--deploy", action="store_true",
                   help="if the gate promotes the model, serve its new index on the GKE cluster")
    r.add_argument("--no-wait", action="store_true", help="return after submitting")
    g = sub.add_parser("promote", help="serve an existing bundle on GKE now (or roll back, or show status)")
    g.add_argument("target", nargs="?", help="pipeline run name (bundle under indexes/) or gs:// / https:// URI")
    g.add_argument("--rollback", action="store_true", help="serve the bundle served before the last switch")
    g.add_argument("--status", action="store_true", help="show the configured and served bundle; change nothing")
    g.add_argument("--timeout", type=int, default=900, help="seconds to wait for the new bundle (default 900)")
    p.add_argument("--spec", default=str(Path(__file__).with_name("glimpse_pipeline.json")))
    args = p.parse_args(argv)

    if args.cmd == "promote":
        modes = sum([bool(args.target), args.rollback, args.status])
        if modes != 1:
            p.error("promote needs exactly one of: a run name or URI, --rollback, --status")
        action = "rollback" if args.rollback else "status" if args.status else "promote"
        promote_to_gke.python_func(index_uri=bundle_uri(args.target or ""), project=PROJECT, zone=ZONE,
                                   cluster=CLUSTER, namespace=NAMESPACE, action=action, timeout_s=args.timeout)
        return 0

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

