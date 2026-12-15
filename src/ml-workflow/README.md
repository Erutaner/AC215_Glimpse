# ml-workflow: the model pipeline on Vertex AI Pipelines (Milestones 3 and 5)

One automated pipeline that takes the retrieval model from data to a served
index, with a quality check before automatic promotion.

```
validate-data ──▶ finetune ──▶ evaluate ──▶ decide ──(better)──▶ build-index ──(deploy=True)──▶ promote-to-gke
 manifests,        LoRA on      glimpse-eval   the gate          photos →          ConfigMap search-index,
 pack, hashes      Spot T4      TextCaps dev   (see below)       HNSW bundle       restart, verify, or roll back
                                + COCO 5K
```

| Step | Runs | What it does |
|---|---|---|
| `validate-data` | Python component | Checks the saved TextCaps split (train, development), the training pack and the COCO Karpathy 5K manifest exist and are in the evaluation format; records image counts and SHA-256 (the run's data version, shown as step metrics). |
| `finetune` | Vertex AI custom job, Spot T4 | Ji's training image (`src/model-finetune`, `python -m app.train`) with the pipeline's hyperparameters. Writes `gs://glimpse-512102-data/runs/<run_name>/`. |
| `evaluate` | Vertex AI custom job, Spot T4 | The same image as `python -m app.evaluate`: Wendy's `glimpse-eval` scores the new weights and the pretrained model on TextCaps development and COCO Karpathy 5K, with bootstrap confidence intervals and paired tests. |
| `decide` | Python component | **Validation gate.** Promote only if TextCaps development Recall@5 ≥ production + `min_gain` **and** COCO Recall@5 ≥ production − `max_coco_drop`. Logs both numbers and the decision as step metrics. |
| `build-index` | Vertex AI custom job, Spot T4 | Only when promoted: `src/search-service` batch job embeds the photo collection with the new model and writes an index bundle to `gs://glimpse-512102-data/indexes/<run_name>/`. |
| `promote-to-gke` | Python component (Kubernetes API) | Only when promoted and `deploy_service=True`: serves the new bundle on the GKE cluster and proves it, or restores the old one. See [Promotion to GKE](#promotion-to-gke-ms5). |

The thresholds (defaults `min_gain=0.0`, `max_coco_drop=0.5` points) encode the
team's MS3 rule. A tie on TextCaps passes, and a COCO drop of up to 0.5 percentage points is allowed. The production model is
`ms3-siglip-b16-r64` (TextCaps dev R@5 93.85, COCO R@5 74.57).

## Run it

Prerequisites: `gcloud auth application-default login`, Editor on
`glimpse-512102`, `uv`, and the `search-indexer` image built once
(`bash src/search-service/deploy/build.sh`).

```bash
cd src/ml-workflow
uv run python pipeline.py compile          # writes glimpse_pipeline.json
uv run python pipeline.py run --smoke      # ~40 min: 1 epoch on 2,000 images, gate vs the pretrained model, 300 photos per index set
uv run python pipeline.py run --run-name ms3-pipe-full --epochs 5    # the full recipe, gate vs production
uv run python pipeline.py run --run-name ms3-production-candidate --epochs 5 --deploy  # served on GKE only if promoted against production
uv run python pipeline.py promote --status                 # which bundle the GKE search service is configured with and serves
uv run python pipeline.py promote "${BUNDLE:?Set BUNDLE to a run name or bundle URI}"   # serve an existing bundle now (same step the pipeline runs)
uv run python pipeline.py promote --rollback               # back to the bundle served before the last switch
```

Or `make pipeline-smoke` from the repository root. The script prints the
console link; the run graph is under **Vertex AI → Pipelines**, each GPU step
also appears under **Training → Custom jobs**, and each step's logs are one
click away in the graph (Cloud Logging).

`--smoke` compares against the pretrained model (`production_run_dir=""`),
because a 1-epoch model trained on 10% of the data is not expected to beat the
production model; the full run compares against production. Combining `--smoke`
with `--deploy` is rejected before compilation or cloud submission, even when a
production run directory is supplied explicitly.

The CLI accepts `--epochs`,
`--limit`, `--index-limit`, `--production-run-dir`, `--min-gain`,
and `--max-coco-drop`. The project, bucket, images and service account are defined at
the top of `pipeline.py`. The pipeline runs as the `glimpse-dev` service account.
W&B tracking is off inside the pipeline (no API key is passed into the job
spec); training runs meant for W&B are submitted with `make finetune-submit`.

## Promotion to GKE (MS5)

Since MS5 the public app runs on GKE (`src/deployment/gke`, cluster `glimpse` in
`us-central1-a`, namespace `glimpse`). The search service downloads the bundle named by
`INDEX_URI` in the ConfigMap `search-index` when it starts; an application release never
changes that value. The pipeline's last step, `promote-to-gke`, is the only automated
writer of it:

1. **Only after the gate.** It sits inside the `promoted` branch (needs `decide == true`)
   and the `auto-deploy` branch (needs `--deploy`). A model the gate rejects never
   reaches the cluster; the compiled graph is checked by `tests/test_pipeline.py`.
2. **Switch.** Writes the new bundle's public HTTPS URI (`gs://glimpse-512102-data/…` →
   `https://storage.googleapis.com/glimpse-512102-data/…`) as `INDEX_URI` and the old
   one as `PREVIOUS_INDEX_URI`, then restarts the `search-service` Deployment. The
   Deployment uses `maxUnavailable: 0`, so the old pod keeps answering searches while
   the new one downloads and loads its index.
3. **Verify.** Waits until the rollout is finished and the old pod is gone, then asks the
   new pod (`/v1/info` through the Kubernetes API) which bundle it loaded. It must be the
   one just promoted.
4. **Roll back on failure.** If the new pod is not ready within `timeout_s` (default 900 s)
   or serves another bundle, the old URI is written back and the pod template is set back
   to the previous revision, which is the old, still-running pod; the step then fails.
5. **Stopped cluster.** The cluster is kept at 0 nodes when nobody uses it. In the
   pipeline the step starts it (node pool to 1, like `cluster.sh start`), promotes, and
   stops it again whatever the outcome. From the command line a stopped cluster is
   refused and nothing is changed; start it first.

It is the logic of Ji's `src/deployment/gke/set_index.sh`, written against the
Kubernetes REST API with `google-auth`, so it runs in a plain Python container in Vertex
AI as `glimpse-dev`, and the same function runs locally behind `pipeline.py promote`
(with your `gcloud auth application-default login` credentials; no kubectl needed).
`set_index.sh` remains the manual tool and reads/writes the same two keys, so the two can
be used interchangeably.

Rollback by hand: `uv run python pipeline.py promote --rollback` (or
`src/deployment/gke/set_index.sh --rollback`). The recorded promotion and rollback on the
public URL are in [`reports/ms5/promotion/`](../../reports/ms5/promotion/README.md).

### Retraining trigger

The training data version and the training image are pinned in
[`training_inputs.json`](training_inputs.json); `pipeline.py` reads its constants from
there. The compiled training command passes `--train-manifest`, `--dev-manifest`
and `--train-pack` explicitly. These override the image's YAML defaults and use the
same paths as the validation step. The trainer applies image transforms and tokenizes
captions. [Dataset preparation](../model-finetune/README.md) creates the manifests
and resized image pack before submission. Publish new data at versioned paths and
keep the evaluation sets comparable to those used for the reference metrics.

A commit to `main` that changes a pinned value runs
[`.github/workflows/retrain.yml`](../../.github/workflows/retrain.yml), which submits a
full pipeline run with `--deploy` (named `retrain-<sha>-<time>`) and links to it in the job
summary. Check the linked Vertex run for training, evaluation and deployment results. A successful Actions submission alone does not establish promotion. The workflow can also be started
by hand from the Actions tab (epochs and deploy are inputs).

What does *not* retrain: photos uploaded to the personal library (they are not training
data), adding the file for the first time, a change to its `_comment` only, and code
changes (the training image is pinned by digest, so new training code takes effect only
once its new image digest is written into `training_inputs.json`). The job uses the same
`GCP_SA_KEY` repository secret as the GKE release job; that account must be able to submit
Vertex AI pipeline runs and act as `glimpse-dev`.

## MS3 smoke run

`pipe-smoke-20261113-135336` (13 November 2026) ran every step. The gate
promoted the 1-epoch candidate over the pretrained model: TextCaps
development R@5 88.30 vs 87.70 (+0.60, needed ≥ 0) and COCO R@5 72.47 vs 72.43
(+0.04, allowed down to −0.5). build-index then wrote a 1,200-photo bundle to
`gs://glimpse-512102-data/indexes/pipe-smoke-20261113-135336/`. auto-deploy was
skipped because the run had `--deploy` off (hence "10/11 steps").

![Vertex AI Pipelines graph of the smoke run: all steps green, the promoted branch expanded, auto-deploy skipped](../../docs/screenshots/ms3/vertex-pipeline-graph.png)

## Tests

```bash
cd src/ml-workflow && uv run --group dev pytest -q
```

The pipeline compiles; `build-index` sits inside the branch that runs only when
`decide` returns true, and `promote-to-gke` inside that branch and `--deploy`; GPU
steps run the training image on a Spot T4; the training inputs come from
`training_inputs.json`; and the gate itself (run on stand-in GCS data) promotes a
passing model, rejects a TextCaps regression or an excessive COCO drop, and falls
back to the pretrained model when there is no production run.

`tests/test_promote_to_gke.py` runs the promotion step against a stand-in Kubernetes API:
promotion with the `gs://` → HTTPS conversion, rollback to the recorded previous bundle,
automatic restore when the new pod never becomes ready or serves the wrong bundle, refusal
on a stopped cluster (nothing written), start-then-stop of a stopped cluster (also when the
promotion fails), no restart when the bundle is already served, and the `promote` command
line.

