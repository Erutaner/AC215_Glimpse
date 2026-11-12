# MS3 Spot baseline handoff - November 11, 2026

Historical preparation report. Completed cloud baseline results and integrated
recovery/resume fixes are in [the current handoff](../baseline-integration/README.md).
The known verified image now requires the reviewed runner overlay described there.

Prepared locally in native Windows PowerShell in MS3/AC215-Glimpse with the
existing .venv/Scripts/python.exe. No local inference, dependency installation,
Docker build, cloud mutation, upload, commit or push was performed. This handoff
supersedes the target and commands in the earlier remote-plan report. Historical
MS2 project glimpse-512102 and its DVC remotes remain untouched.

## Target and execution boundary

User-confirmed target: ac215-508622, us-central1; billing active with $300 eligible
credit; Vertex/Agent Platform, Cloud Build and Artifact Registry APIs enabled;
preemptible T4 quota 1 and preemptible CPUs 42. Regular T4 quota 0 does not block
this plan. These facts were supplied by the user, not checked with authenticated
gcloud here. gcloud/Docker were unavailable at the previous workstation inspection.

Vertex CustomJob: one worker, n1-highmem-8 (8 vCPUs, 52 GiB), one
NVIDIA_TESLA_T4 (16 GiB), 100 GiB pd-ssd, scheduling.strategy=SPOT. The official
[GPU compatibility table](https://docs.cloud.google.com/vertex-ai/docs/training/configure-compute)
allows one T4 with this machine. Quota is sufficient for one such job at a time;
Spot availability is not guaranteed. This is a temporary evaluation worker, not
a deployed inference endpoint. Smoke and full comparison use this same machine
type, accelerator, image digest, CPU thread limits and precision.

Initial proposed timeouts: Cloud Build 60 minutes, smoke 60 minutes (four models),
full 4 hours (eight combinations). These are operational bounds, not measured
runtime predictions. Review after smoke. Cancel manually after 30 minutes pending
if Spot capacity is unavailable; maxWaitDuration is documented for FLEX_START,
so it is deliberately absent from the Spot payload.

disableRetries=true and restartJobOnWorkerRestart=false request no internal-error
retry/restart. There is no application retry or checkpoint/resume logic. Google
[documents platform preemption restarts](https://docs.cloud.google.com/vertex-ai/docs/training/use-spot-vms)
(up to six); do not interpret application flags as a guarantee against all
platform behavior. A restarted entry point creates a fresh UUID attempt.
Completed remote combinations remain, while an in-flight interrupted combination
may be lost. A missing completion marker means incomplete/unreceived, never success.

## Fixed inputs and identity

| Dataset | Images / t2i gallery | Captions / i2t gallery | Manifest SHA-256 |
|---|---:|---:|---|
| TextCaps smoke only | 100 | 500 | 7dac7d490f177322b8e60ad1dd36ca55b0bbe3c307ea4c7624d553e3c9840fd8 |
| Complete saved TextCaps development | 2,196 | 10,973 | 89a57d55f83197f860e4eb44eaa1db5f8f17dfeb0f21dda80f30df3093c70f8e |
| COCO 2014 Karpathy 5K test | 5,000 | 25,010 | 7ad63d7485289b36b218dd1b1577d48688cb79fabd6fdab1ba724afebff622fd |

COCO is the same MS2 source: nlphuji/mscoco_2014_5k_test_image_text_retrieval,
conversion revision fb42856fbf2ecad4d1382679f0abb33cab9fc952, TEST/test/0000.parquet
and 0001.parquet. All official image IDs and captions are preserved, including
4,990 five-caption and 10 six-caption images. Wendy's original prepare-coco uses
val2017; do not substitute that converter or a 25,000-caption variant for this
MS2-compatible adapter. Detailed provenance and shard checksums remain in
../resumed/coco-provenance.json and scripts/ms3/remote/pinned-assets.json.

Saved tentative seed-42 split IDs SHA-256:
58e3cac9d82bcb143ee84d7e1cfced050adce2fcee6b2fdda3c3314de63ac86b.
Full bundle contains the three unchanged manifests, 7,196 unique image files and
metadata/split_ids.json: exactly 7,200 files. Smoke images are a subset of dev.
No train-only or official-validation image/manifest is included. All image hashes
were matched to prior successful decode ledgers, then all archive member hashes
and exact membership checked independently in a streaming pass. No image decoding
was repeated. Relative manifest paths resolve unchanged under /data.

| Local upload artifact | Bytes | SHA-256 |
|---|---:|---|
| tmp/remote-handoff/textcaps-smoke100.tar | 31,375,360 | 0afe09d5f5d201c0e7a052bf971227a7b0cd55ca879de4b325a8b915330e7682 |
| tmp/remote-handoff/full-evaluation.tar | 1,450,782,720 | d0423789d1d29dfa30a7cf48482649127bf5aa9e2d9df00dda32a1e39460aaee |
| tmp/remote-handoff/spot-eval-code.tar.gz | see code-bundle.json | see code-bundle.json |

Code, reports, tests, dependency lock and data/weight inventories belong in Git
after review; data, archives, environments and weights remain ignored. The small
code bundle includes the inventories but no image/model bytes or credentials.
Upload the two data TARs as immutable content-identified inputs to the new bucket.
Workers retrieve pinned public model/tokenizer sources sequentially before any
inference, verifying SHA-256 and then working offline. Cached local weights are
preserved; no need to upload them. They are downloaded anew on ephemeral workers;
manual reruns can incur fetch time. Do not upload raw archives, OCR JSON or Parquet
again for this evaluation: their needed information is already in the manifests.

Keep current DVC remotes unchanged. Next versioning step, separately approved:
track validated images, source annotations/OCR and manifests using .dvc pointers
and Git-tracked split/provenance/hash reports, with a new named personal-project
remote or separate data repository. Do not repoint or push to the historical
MS2 bucket. This bounded evaluation uses explicit GCS input URIs instead.

## Preserved evaluator and resource behavior

Models in order: clip-vit-b32 (ViT-B-32-quickgelu/openai), clip-vit-l14
(ViT-L-14-quickgelu/openai), openclip-vit-b32-laion2b
(ViT-B-32/laion2b_s34b_b79k), siglip-vit-b16 (ViT-B-16-SigLIP/webli).
No fine-tuned checkpoint. Model-specific OpenCLIP transforms/tokenizers retained.
QuickGELU assertions, real tokenizer execution, FP32 parameter placement on CUDA,
FP16 encoding autocast, finite normalized FP32 embeddings, rank bounds, caption
alignment and dataset/cache fingerprints are checked per worker. Seed 42,
deterministic algorithms, n_boot=1000, one loader thread, initial image batch 8,
text batch 32, embedding cache disabled. No data limit on full jobs.

Each model-dataset combination has its own process and unique attempt/dataset/model
directory. After it completes (or fails normally), logs/ranks/metrics/runtime/
examples are uploaded immediately, completion.json last, before the next process.
Failure stops the run. Manually rerun a selected combination; do not silently skip
examples or change models. On CUDA OOM, inspect stderr/resources, then explicitly
rerun with --batch-size 4 (text batch becomes 16); keep precision/protocol fixed,
record the change and use matching settings for throughput comparisons. No auto retry.

The Linux guard uses host MemAvailable bounded by current/ancestor cgroup v2
memory.max/current or v1 limit/usage; stop below 1 GiB effective available memory.
Linux Committed_AS/CommitLimit are not Windows commit utilization and no longer
trigger a false 90% stop. Effective/host RAM sampled every 0.25 s; worker RSS/high
water/virtual bytes and GPU used/total/utilization sampled and printed every 5 s.
Sampling is not an OOM guarantee. Worker records peak RSS and peak allocated CUDA,
package versions, GPU/driver, image digest, architecture/pretrained identity and
pinned source hashes. A killed Spot VM cannot guarantee final log upload.

Wendy's ranking is already exact and chunked over queries against the entire
candidate gallery, with strict-greater ties and best-positive i2t rank unchanged.
COCO's t2i chunk 2048 x 5000 FP32 is ~39.1 MiB plus ~9.8 MiB comparison temporary;
i2t chunk 512 x 25010 is ~48.9 MiB each score/float temporary plus ~12.2 MiB masks.
Conservative live ranking temporaries remain under ~250 MiB, not a retained full
125-million-score matrix. Embeddings at maximum candidate width 768 require
~88 MiB for COCO. Cluster bootstrap block 200 x 5000: ~7.63 MiB indices and
~15.3 MiB sampled arrays, roughly <40 MiB working space. Keep existing chunk/block
sizes; no evaluator rewrite needed. CPU ranking performs ~192 billion dot-product
multiply-accumulates across both directions at width 768; BLAS/runtime is unknown
until remote smoke/full measurement. Small-gallery results cannot replace this.

Metrics remain R@1/5/10, MRR, medR both directions, 95% image-cluster percentile
bootstrap CIs for recall/MRR, existing mentions_text t2i slices. No invented medR
CI. Existing paired compare remains available for later justified comparisons.
No new protocol choice blocks the requested baseline comparison: membership,
gallery and 25,010 COCO captions are explicit. The tentative dev split and
pretrained-data contamination limit interpretation; final model-selection
criteria/team split ratification remain separate decisions, not smoke-score claims.

## Cloud Shell commands - proposed, NOT executed

After explicit setup/spending authorization, open authenticated Cloud Shell in
ac215-508622. Use its Upload file action to transfer the three named artifacts
from tmp/remote-handoff (1.35 GiB full TAR, not the dataset directories). Keep data
TARs outside the extracted build source. Cloud Shell persistent home has limited
space; this handoff avoids putting Docker layers or weights there. If upload UI
cannot handle the file, use gcloud storage cp from an authenticated workstation
with gcloud installed; do not paste credentials or keys into files. No local SDK
installation is part of this task. Commands below assume TARs are in $HOME.

```bash
set -euo pipefail
export PROJECT=ac215-508622 REGION=us-central1
export BUCKET=ac215-508622-ms3-eval REPO=ms3-eval
export WORKER_SA="glimpse-eval-worker@$PROJECT.iam.gserviceaccount.com"
export BUILD_SA="glimpse-eval-build@$PROJECT.iam.gserviceaccount.com"
export IMAGE="$REGION-docker.pkg.dev/$PROJECT/$REPO/evaluator:ms3-spot-v1"
gcloud auth list
gcloud projects describe "$PROJECT"
mkdir -p "$HOME/glimpse-ms3-spot"
tar -xzf "$HOME/spot-eval-code.tar.gz" -C "$HOME/glimpse-ms3-spot"
cd "$HOME/glimpse-ms3-spot"
# Compare code TAR SHA with code-bundle.json from the local handoff.
sha256sum "$HOME/spot-eval-code.tar.gz"
printf '%s  %s\n' \
  0afe09d5f5d201c0e7a052bf971227a7b0cd55ca879de4b325a8b915330e7682 "$HOME/textcaps-smoke100.tar" \
  d0423789d1d29dfa30a7cf48482649127bf5aa9e2d9df00dda32a1e39460aaee "$HOME/full-evaluation.tar" | sha256sum -c -
```

Proposed names above require availability/retention confirmation. Bucket must be
regional STANDARD us-central1, private with uniform access. Setup principal needs
permission to create bucket/repository/SAs and bind scoped IAM. Submission principal
needs aiplatform custom-job create/get/list/cancel (e.g. roles/aiplatform.user),
Cloud Build submission rights (e.g. roles/cloudbuild.builds.editor), service usage,
and actAs on the two SAs. An admin should grant those to the named submitter if
absent; do not grant Owner to workers. Check the account before running mutations.

```bash
# SETUP MUTATIONS: execute only once, after authorization; inspect if names exist.
gcloud services enable iam.googleapis.com storage.googleapis.com logging.googleapis.com \
  --project="$PROJECT"
gcloud storage buckets create "gs://$BUCKET" --project="$PROJECT" --location="$REGION" \
  --default-storage-class=STANDARD --uniform-bucket-level-access --public-access-prevention
gcloud artifacts repositories create "$REPO" --project="$PROJECT" --location="$REGION" \
  --repository-format=docker
gcloud iam service-accounts create glimpse-eval-worker --project="$PROJECT"
gcloud iam service-accounts create glimpse-eval-build --project="$PROJECT"
for SA in "$WORKER_SA" "$BUILD_SA"; do
  gcloud storage buckets add-iam-policy-binding "gs://$BUCKET" \
    --member="serviceAccount:$SA" --role=roles/storage.objectViewer
done
gcloud storage buckets add-iam-policy-binding "gs://$BUCKET" \
  --member="serviceAccount:$WORKER_SA" --role=roles/storage.objectCreator
gcloud artifacts repositories add-iam-policy-binding "$REPO" --project="$PROJECT" --location="$REGION" \
  --member="serviceAccount:$BUILD_SA" --role=roles/artifactregistry.writer
gcloud projects add-iam-policy-binding "$PROJECT" --member="serviceAccount:$BUILD_SA" --role=roles/logging.logWriter
gcloud projects add-iam-policy-binding "$PROJECT" --member="serviceAccount:$BUILD_SA" --role=roles/serviceusage.serviceUsageConsumer
PROJECT_NUMBER=$(gcloud projects describe "$PROJECT" --format='value(projectNumber)')
# Ensure the Vertex service agent exists, then grant image-pull read on this repo.
gcloud beta services identity create --service=aiplatform.googleapis.com --project="$PROJECT"
gcloud artifacts repositories add-iam-policy-binding "$REPO" --project="$PROJECT" --location="$REGION" \
  --member="serviceAccount:service-$PROJECT_NUMBER@gcp-sa-aiplatform.iam.gserviceaccount.com" --role=roles/artifactregistry.reader
gcloud artifacts repositories add-iam-policy-binding "$REPO" --project="$PROJECT" --location="$REGION" \
  --member="serviceAccount:$WORKER_SA" --role=roles/artifactregistry.reader
# Replace with the actual authorized principal. Service-account login uses serviceAccount:.
CALLER_MEMBER="user:REPLACE_WITH_AUTHENTICATED_EMAIL"
for SA in "$WORKER_SA" "$BUILD_SA"; do
  gcloud iam service-accounts add-iam-policy-binding "$SA" --project="$PROJECT" \
    --member="$CALLER_MEMBER" --role=roles/iam.serviceAccountUser
done
```

Worker has object read/create on this dedicated bucket, no object deletion and no
project-wide storage role. Unique result names avoid overwriting objects. Build
identity reads this bucket and writes only its registry repo plus build logs;
submitter uploads source, not the build identity. Google-managed service agents
retain their normal managed roles. No service-account keys are created. If an
organization policy denies default service-agent access, have an admin inspect
the specific denial rather than broaden roles blindly.

```bash
# UPLOAD (only after authorization). Content hashes are part of input object names.
export SMOKE_URI="gs://$BUCKET/inputs/0afe09d5f5d201c0-textcaps-smoke100.tar"
export FULL_URI="gs://$BUCKET/inputs/d0423789d1d29dfa-full-evaluation.tar"
export RESULTS_URI="gs://$BUCKET/results/ms3-baselines"
gcloud storage cp --no-clobber "$HOME/textcaps-smoke100.tar" "$SMOKE_URI"
gcloud storage cp --no-clobber "$HOME/full-evaluation.tar" "$FULL_URI"
# Remote Cloud Build; filtered source excludes data, weights, environment, secrets.
gcloud builds submit . --project="$PROJECT" --region="$REGION" \
  --config=scripts/ms3/remote/cloudbuild.yaml \
  --ignore-file=scripts/ms3/remote/build.gcloudignore \
  --gcs-source-staging-dir="gs://$BUCKET/build-source" --substitutions="_IMAGE=$IMAGE"
DIGEST=$(gcloud artifacts docker images describe "$IMAGE" --project="$PROJECT" --format='value(image_summary.digest)')
test -n "$DIGEST"
export IMAGE_DIGEST_URI="${IMAGE%:*}@$DIGEST"
printf '%s\n' "$IMAGE_DIGEST_URI"
# Save this digest with the run; reuse it, not the mutable tag, for every job.
python3 scripts/ms3/remote/render_vertex_job.py --image-uri "$IMAGE_DIGEST_URI" \
  --service-account "$WORKER_SA" --bundle-uri "$SMOKE_URI" --results-uri "$RESULTS_URI" \
  --phase smoke --max-run-seconds 3600 --out vertex-smoke.json
SMOKE_JOB=$(gcloud ai custom-jobs create --project="$PROJECT" --region="$REGION" \
  --display-name=glimpse-ms3-spot-smoke --config=vertex-smoke.json --format='value(name)')
printf '%s\n' "$SMOKE_JOB"
```

The container explicitly installs torch 2.6.0 / torchvision 0.21.0 CUDA 12.4 wheels
from PyTorch's cu124 index, then the existing Linux lock, then Wendy's package
with --no-deps. It never uses uv sync, which would apply Wendy's Linux CPU-wheel
rule. Build asserts CUDA version 12.4 and checks dependencies; runtime asserts GPU
visibility. No local environment was changed. Linux pins: open_clip_torch 2.29.0,
transformers 4.47.1, huggingface_hub 0.36.2, tokenizers 0.21.4, pyarrow 21.0.0,
numpy 2.5.4, pillow 13.0.0, fsspec 2026.9.0, gcsfs 2026.10.1. Existing lock pins
all dependencies; construction/tokenization of SigLIP runs in smoke, not merely
an AutoTokenizer import. CUDA-capable image build/driver compatibility remain
unverified until Cloud Build/remote smoke. Do not infer readiness from metadata.

```bash
# MONITOR/CANCEL: JOB can be full resource name or numeric CustomJob ID.
export JOB="$SMOKE_JOB"
gcloud ai custom-jobs describe "$JOB" --project="$PROJECT" --region="$REGION"
gcloud ai custom-jobs stream-logs "$JOB" --project="$PROJECT" --region="$REGION"
# Alternative finite log read (Ctrl-C above ends streaming, not the paid job):
gcloud logging read "resource.type=\"aiplatform_custom_job\" AND resource.labels.job_id=\"${JOB##*/}\"" \
  --project="$PROJECT" --limit=100 --format=json
gcloud storage ls --recursive "$RESULTS_URI/"
# Execute only if cancellation is intended:
# gcloud ai custom-jobs cancel "$JOB" --project="$PROJECT" --region="$REGION"
```

After the smoke job is SUCCEEDED, retrieve its completion markers/runtime and
confirm all four combinations complete, correct T4/FP32/autocast/tokenizer/
activation/fingerprints and finite aligned outputs. Smoke scores are environment
checks only. Proceed directly to full baseline once it passes and remaining
budget/time are acceptable; use exactly the same image digest and hardware.

```bash
# FULL: deliberately separate from smoke; only after reviewing its pass evidence.
python3 scripts/ms3/remote/render_vertex_job.py --image-uri "$IMAGE_DIGEST_URI" \
  --service-account "$WORKER_SA" --bundle-uri "$FULL_URI" --results-uri "$RESULTS_URI" \
  --phase full --max-run-seconds 14400 --out vertex-full.json
FULL_JOB=$(gcloud ai custom-jobs create --project="$PROJECT" --region="$REGION" \
  --display-name=glimpse-ms3-spot-full --config=vertex-full.json --format='value(name)')
export JOB="$FULL_JOB"
# MANUAL RERUN: one combination, fresh UUID attempt, no automatic checkpointing.
# Set batch 4 only for a diagnosed CUDA OOM; default is the original batch 8.
python3 scripts/ms3/remote/render_vertex_job.py --image-uri "$IMAGE_DIGEST_URI" \
  --service-account "$WORKER_SA" --bundle-uri "$FULL_URI" --results-uri "$RESULTS_URI" \
  --phase full --model clip-vit-l14 --dataset coco-karpathy5k --batch-size 8 \
  --max-run-seconds 3600 --out vertex-rerun.json
# Submit only after the current job is terminal (quota is one T4).
# gcloud ai custom-jobs create --project="$PROJECT" --region="$REGION" \
#   --display-name=glimpse-ms3-spot-rerun-l14-coco --config=vertex-rerun.json

# RESULTS FOR JI (after outputs exist):
mkdir -p received ji-handoff
gcloud storage rsync --recursive "$RESULTS_URI" received
python3 scripts/ms3/remote/export_comparison.py --results-root received --out-dir ji-handoff
```

Exporter preserves every attempt rather than selecting the best score, flags
missing combinations/incomplete downloads, separates smoke/full CSV and JSON,
and includes gallery sizes, model/architecture/pretrained/pinned checkpoint
sources, fingerprints, metrics/CIs, runtime, hardware/image, and completion status.
Recall/MRR are fractions; medR is rank. CIs only where Wendy computes them.
Send Ji full CSV/JSON plus original rank NPZ/metric JSON/runtime/resource logs
and this manifest/asset identity record. Missing metrics are blank, never zero.
Unexpected conflicting successful attempts require inspection, not score picking.
Baseline-readiness requires all eight full combinations complete on matching
galleries/hardware/protocol; no claim of completed baselines is made here.

## Costs and remaining approvals/inputs

Official USD list prices inspected November 11, 2026; no authenticated billing
quote or runtime measurement. Spot prices can change and stock is interruptible.
The [Spot pricing page](https://cloud.google.com/spot-vms/pricing?hl=en) currently
lists n1-highmem-8 at $0.255272/hour and T4 at $0.19/hour in its Iowa tables:
infrastructure subtotal $0.445272/hour. The
[Vertex pricing page](https://cloud.google.com/vertex-ai/pricing) says custom
training management fees can be additional; its standard n1-highmem-8 + T4
reference is $0.5441938 + $0.4025 = $0.9466938/hour, not a Spot quote. Allow
$0.60-$1.00/hour for planning compute including management uncertainty, confirm
applicable SKUs in the project pricing calculator before launch. Provision/fetch/
load time and interrupted/repeated work count. The exact live billed Spot total
is unresolved; do not treat the infrastructure subtotal as all-in pricing.

| Item | Initial planning quantity | Estimate before credit/free tiers |
|---|---|---|
| Setup cloud APIs/SAs/bucket/repo | no dedicated compute running | no fixed creation charge; usage below |
| Cloud Build E2_HIGHCPU_8 | 15-60 min; duration unknown | $0.234-$0.936 plus disk/source/log usage |
| Smoke worker | 0-1 h limit | ~$0.60-$1.00 compute allowance |
| Full worker | 0-4 h limit | ~$2.40-$4.00 compute allowance |
| 100 GiB boot SSD | 5 worker h | ~$0.12-$0.14 (platform SKU dependent) |
| Regional Standard GCS inputs/reports/build source | ~1.5-2 GiB x 1 month | ~$0.03-$0.04 plus operations/soft-deleted versions |
| Artifact Registry image | assumed 8-12 GiB x 1 month; size unmeasured | ~$0.80-$1.20 before free 0.5 GiB |

[Cloud Build](https://cloud.google.com/build/pricing) lists $0.0156/minute for
E2_HIGHCPU_8. [SSD](https://cloud.google.com/compute/disks-image-pricing) lists
$0.000232877/GiB-hour; platform disk markup can differ.
[GCS](https://cloud.google.com/storage/pricing) regional Standard rate is
$0.000027397/GiB-hour (~$0.02/GiB-month), with operations/transfer separate.
[Artifact Registry](https://cloud.google.com/artifact-registry/pricing) is
~$0.10/GiB-month above the first 0.5 GiB. Same-region GCS/registry minimizes
transfer costs; downloading only small results minimizes internet egress. Public
HF downloads are ingress but still consume paid worker time. No endpoint stays
running. Logs, build staging, retained/soft-deleted objects and retries can add
costs; no automatic cleanup is configured or authorized.

Propose **$10 initial spend allowance**, build <=1 h + smoke <=1 h + full <=4 h,
one job at a time, no automatic application retry, 30-day small-input/image
retention planning assumption. Estimated initial usage ~$4-$8 including a month
of assumed image storage; runtime could hit the limits before finishing. $10 is
not a hard billing cap, and the $300 credit is not authorization to spend it.
Confirm budget and timeouts explicitly before executing. Budget alerts are not
hard caps and are not configured by this preparation.

Exact remaining inputs:

1. Approval to create scoped SAs/IAM, private regional bucket and Docker repo,
   upload the prepared inputs, run one Cloud Build, then smoke/full within the
   proposed timeouts/$10 allowance (or supply replacements).
2. Confirm proposed globally unique bucket ac215-508622-ms3-eval is available,
   repo ms3-eval, identity names and input/result prefixes; confirm retention and
   cancellation owner. Names are prepared, not resources that already exist.
3. Actual authenticated submission/admin principal and required create/actAs/IAM
   permissions in ac215-508622; no secrets or service-account key files needed.
4. Built container digest (produced by authorized Cloud Build) and live Spot
   capacity/current billing SKUs. Same hardware must be retained across comparison.

No pending regular T4 quota or protocol invention is required to start Spot smoke.

## Local verification and reproduction

Executed from the existing checkout, Windows PowerShell, existing environment:

```powershell
.\.venv\Scripts\python.exe scripts/ms3/remote/prepare_full_handoff.py
.\.venv\Scripts\python.exe scripts/ms3/remote/remote_eval.py plan --phase smoke
.\.venv\Scripts\python.exe scripts/ms3/remote/remote_eval.py plan --phase full
.\.venv\Scripts\python.exe -m pytest tests src/glimpse-eval/tests -q
uv --no-cache pip check --python .venv/Scripts/python.exe
.\.venv\Scripts\python.exe scripts/ms3/remote/package_code.py
```

Full bundle preparation passed as described; 40 tests passed, including
the supplied evaluator tests and new rank/guard/orchestration/export tests. Final
verification evidence is in validation.json. Model-free payload rendering checks
SPOT, one worker/T4, timeout and manual selections. Existing 76-package Windows
environment is consistent. Initial plain uv pip check hit an access-denied cache
initialization in the sandbox; the metadata-only --no-cache check passed without
installing anything, changing permissions or touching caches. Linux lock/container
have not been installed/built here. No real remote or local inference ran.

Changed current-task files: remote_eval.py, render_vertex_job.py,
prepare_full_handoff.py, package_code.py, export_comparison.py, cloudbuild.yaml,
build.gcloudignore, full-data-inventory.json, tests/test_remote_handoff.py and
this report/handoff pointers. Wendy's model mappings, ranking/bootstrap code,
split files, validated assets, local environment and DVC config were preserved.
