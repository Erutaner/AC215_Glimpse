# ml-workflow: the model pipeline on Vertex AI Pipelines (Milestone 3)

One automated pipeline that takes the retrieval model from data to a served
index, and only replaces what is in production when the new model is better.

```
validate-data ──▶ finetune ──▶ evaluate ──▶ decide ──(better)──▶ build-index ──(deploy=True)──▶ deploy
 manifests,        LoRA on      glimpse-eval   the gate          30k photos →      Cloud Run
 pack, hashes      Spot T4      TextCaps dev   (see below)       HNSW bundle       INDEX_URI
                                + COCO 5K
```

| Step | Runs | What it does |
|---|---|---|
| `validate-data` | Python component | Checks the saved TextCaps split (train, development), the training pack and the COCO Karpathy 5K manifest exist and are in the evaluation format; records image counts and SHA-256 (the run's data version, shown as step metrics). |
| `finetune` | Vertex AI custom job, Spot T4 | Ji's training image (`src/model-finetune`, `python -m app.train`) with the pipeline's hyperparameters. Writes `gs://glimpse-512102-data/runs/<run_name>/`. |
| `evaluate` | Vertex AI custom job, Spot T4 | The same image as `python -m app.evaluate`: Wendy's `glimpse-eval` scores the new weights and the pretrained model on TextCaps development and COCO Karpathy 5K, with bootstrap confidence intervals and paired tests. |
| `decide` | Python component | **Validation gate.** Promote only if TextCaps development Recall@5 ≥ production + `min_gain` **and** COCO Recall@5 ≥ production − `max_coco_drop`. Logs both numbers and the decision as step metrics. |
| `build-index` | Vertex AI custom job, Spot T4 | Only when promoted: `src/search-service` batch job embeds the photo collection with the new model and writes an index bundle to `gs://glimpse-512102-data/indexes/<run_name>/`. |
| `deploy` | gcloud container | Only when promoted and `deploy_service=True`: points the Cloud Run service at the new bundle (a new revision; the old one stays for rollback). |

The thresholds (defaults `min_gain=0.0`, `max_coco_drop=0.5` points) encode the
team's MS3 rule: improve TextCaps without losing COCO. The production model is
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
uv run python pipeline.py run --run-name ms3-production-candidate --epochs 5 --deploy  # deploy only if promoted against production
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

Settings: every pipeline input can be changed from the command line (`--epochs`,
`--limit`, `--index-limit`, `--production-run-dir`, `--min-gain`,
`--max-coco-drop`); project, bucket, images and service account are constants at
the top of `pipeline.py`. The pipeline runs as the `glimpse-dev` service account.
W&B tracking is off inside the pipeline (no API key is passed into the job
spec); training runs meant for W&B are submitted with `make finetune-submit`.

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
`decide` returns true; GPU steps run the training image on a Spot T4; and the
gate itself (run on stand-in GCS data) promotes a better model, rejects one that
is not better, rejects one that loses COCO, and falls back to the pretrained
model when there is no production run.

