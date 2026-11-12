# Remote evaluation preparation, November 11, 2026

Historical report. The personal-project target and executable commands are now
superseded by [the Spot handoff](../spot-plan/README.md). Do not execute the old
MS2-project commands below for the current evaluation.

The remote smoke entry point, Linux GPU container configuration, pinned-source
asset handoff and portable smoke-data bundle are prepared. Actual remote target
and budget approval remain unresolved. No live cloud inventory could be obtained
from this workstation. No local model inference was run during this task.

## Loader review without loading a model

Confirmed by reading the installed OpenCLIP 2.29.0 factory and evaluator source

- OpenClipEncoder calls create_model_and_transforms with device=self.device.
  OpenCLIP's default precision is fp32. Its CLIP constructor creates parameter
  storage before model.to(device), and then loads the pretrained checkpoint.
  Passing device controls placement but does not create the CLIP graph on a
  meta device or eliminate all transient host allocation.
- OpenCLIP load_checkpoint defaults device='cpu', calls load_state_dict, then
  model.load_state_dict. The safetensors path uses load_file(device='cpu'). CPU
  checkpoint tensor storage can coexist with the already-constructed model and
  its GPU parameter storage. L/14's cached safetensors file is 1,710,517,724 bytes.
- The outer encoder's subsequent model.to(self.device) is redundant when device
  and dtype are already unchanged. That call alone is not evidence of a second
  full model copy. No explicit second checkpoint load runs for these base models,
  because the fine-tuned checkpoint argument is None.
- Parameters are FP32 by default. FP16 autocast is entered only for encoding.
  That lowers encoding activation precision and does not reduce initial model
  construction/checkpoint storage. The remote entry retains the same behavior.

The preceding run recorded L/14 private committed bytes of 7,569,555,456 at the
last sample, system commit 99.063%, only 5.44 MiB available RAM, and GPU usage
2,909/8,188 MiB. Its process was terminated by the guard before returning a
model or metrics. stderr contained no model traceback. Potential additional
contributors include conversion temporaries, allocator/driver behavior and
Windows GPU-memory accounting. Their contribution was not measured. The exact
7 GiB demand cannot be derived confidently from the available logs. No broad
loader refactor or unmeasured precision change was made in this task.

## Existing cloud evidence and missing access

Repository evidence from .env.example, src/deployment/README.md, create_vm.sh,
src/model-deploy/README.md, src/model-training/README.md and .dvc/config gives

| Setting | Recorded value | Verification status |
|---|---|---|
| Project | glimpse-512102 | repository configuration |
| Region / zone | us-central1 / us-central1-a | repository configuration |
| GCS bucket | gs://glimpse-512102-data | existing DVC/storage convention |
| DVC prefix | gs://glimpse-512102-data/dvc | existing config, untouched |
| MS2 VM | glimpse-dev, e2-standard-4, 16 GB RAM, CPU-only | documented deployment |
| VM service account | glimpse-dev@glimpse-512102.iam.gserviceaccount.com | documented VM identity |

The VM's identity/access does not establish authorization for Vertex jobs.
The checked checkout's ml-workflow README describes planned Vertex steps, and
its model-deploy README describes an embedding HTTP service. A deployed endpoint
is not treated as an evaluation worker. The documented CPU-only VM does not
satisfy this plan's GPU requirement.

No gcloud/gsutil/docker executable was found on PATH or at the inspected standard
Cloud SDK locations. GOOGLE_APPLICATION_CREDENTIALS was unset, the checked
standard ADC files were absent, and .dvc/config.local was absent. Consequently
no authenticated resource, quota, region, bucket-location or billing inspection
was performed. Existing Vertex infrastructure mentioned by the user may exist,
but no usable GPU job target, container registry or budget is established here.

On an already authenticated machine, the following read-only checks can establish
current state. These commands were prepared and have not been executed here.

```bash
gcloud auth list
gcloud config list --format=json
gcloud compute instances list --project=glimpse-512102
gcloud ai custom-jobs list --project=glimpse-512102 --region=us-central1
gcloud ai endpoints list --project=glimpse-512102 --region=us-central1
gcloud storage buckets describe gs://glimpse-512102-data
gcloud artifacts repositories list --project=glimpse-512102 --location=us-central1
```

Also inspect the selected GPU's regional quota and the permissions of the
proposed worker service account before choosing a target. No endpoints, VMs,
IAM policies, DVC remotes or cloud configuration were changed.

## Prepared execution path

The proposed service is a single-worker Vertex AI CustomJob in the repository's
recorded us-central1 region, subject to confirming that project/region. An
existing GPU VM with permission to run a container is another supported execution
path. Neither a specific GPU VM nor a Vertex machine/GPU combination was selected
as available. The required target inputs are listed below.

scripts/ms3/remote/remote_eval.py reuses Wendy's cli.run_eval. Plan mode imports
no Torch or model code. Run mode stages the portable data bundle, verifies every
file identity, downloads/verifies all pinned weights/tokenizer files, then starts
four separate worker processes in this order

1. clip-vit-b32, using ViT-B-32-quickgelu/openai.
2. clip-vit-l14, using ViT-L-14-quickgelu/openai.
3. openclip-vit-b32-laion2b, using ViT-B-32/laion2b_s34b_b79k.
4. siglip-vit-b16, using ViT-B-16-SigLIP/webli.

Each worker uses the unchanged 100-image/500-caption TextCaps development
manifest, image batch 8, text batch 32, one loader thread, seed 42, 1,000 bootstrap
resamples, CUDA FP32 parameters with FP16 encoding autocast, and no embedding
cache. Worker model/tokenizer loading is offline after the separate fetch stage.
Actual activations, tokenizer execution, finite normalized embeddings, caption
alignment, bounded ranks, fingerprints, cache keys, examples, versions, host peak
RSS, CUDA peak allocation and GPU identity/driver are recorded.

The parent waits for each worker to exit before proceeding. A failure stops the
sequence and retains partial outputs. System memory is sampled every 0.25 s
while encoding/loading. Below 1 GiB available RAM or above 90% Linux commit
usage triggers termination. Linux Committed_AS/CommitLimit are reservation
counters whose meaning depends on host overcommit configuration. Inspect and
record that configuration on the selected worker. Sampling still cannot guarantee
prevention of abrupt spikes. A smaller batch can be proposed after reviewing a
CUDA OOM, with a new run record. The script does not silently change batch/model.

Use the same confirmed machine type, GPU model/count, image digest, package lock,
precision and batch policy for the eventual full model comparison. Vertex can
assign a different physical GPU on a later job, so verify the recorded hardware
rather than assuming identical device identity. Full comparison commands are
not launched by this preparation. Use the complete 5,000-image COCO gallery and
the agreed TextCaps development gallery when that work is authorized. Official
TextCaps validation remains reserved for final evaluation.

## Linux GPU container and package identity

Dockerfile is scripts/ms3/remote/Dockerfile, with a Dockerfile-specific context
allowlist. Only evaluator code, its package metadata/README and the remote
scripts/small JSON inventories enter the build context. Data, weights, local
environments and reports are excluded from the image.

The base is python:3.12-slim, with uv 0.12.13. The build explicitly installs
Torch 2.6.0 and torchvision 0.21.0 from the official cu124 index first. The resolved
Linux lock pins torch==2.6.0+cu124 and torchvision==0.21.0+cu124. It installs the
evaluator editable with --no-deps after installing the locked dependencies.
It never invokes uv sync, which would apply the package's Linux CPU-wheel rule.
The build checks torch.version.cuda == '12.4', and workers require CUDA availability.

The Linux top-level pins match the tested core environment, including OpenCLIP
2.29.0, Transformers 4.47.1, Hub 0.36.2, tokenizers 0.21.4, NumPy 2.5.4, Pillow
13.0.0 and PyArrow 21.0.0. requirements-linux.lock.txt resolves transitive packages
for Linux x86_64 / Python 3.12. Its closure can differ from the Windows lock.
The build writes /opt/eval-installed.txt, and workers record actual distributions.
The base tag and uv tag must be resolved to immutable digests for an approved
build. Record the resulting image digest and use it for every comparable run.

No container was built here because Docker is unavailable. The selected Linux
runtime, GPU driver and container still require remote smoke validation.

## Portable handoff and storage

The local smoke bundle is tmp/remote-handoff/textcaps-smoke100.tar, 31,375,360
bytes, about 29.92 MiB. It contains the byte-identical manifest and exactly 100
image files with their existing relative layout. Its SHA-256 is
0afe09d5f5d201c0e7a052bf971227a7b0cd55ca879de4b325a8b915330e7682.
The manifest SHA-256 remains
7dac7d490f177322b8e60ad1dd36ca55b0bbe3c307ea4c7624d553e3c9840fd8.
Bundle membership and all file hashes passed lightweight verification. Preparing
this bundle read about 30 MiB of images without decoding or changing them.

| Artifact | Proposed handling |
|---|---|
| Evaluator, scripts, Linux lock, data inventory, pinned sources, compact reports | reviewed Git/code handoff and container image |
| Smoke tar | upload once to a confirmed prefix in the existing bucket, after authorization |
| Full TextCaps images/annotations/OCR, fixed splits and manifests | later DVC versioning and GCS publication using existing remotes |
| COCO images and manifest | later DVC publication, or rebuild from the two pinned parquet shards and compare manifest/image hashes |
| Model/tokenizer weights | worker fetches pinned HF revisions and verifies supplied hashes; upload of local weights is optional |
| Evaluation outputs | small JSON/NPZ/logs to a confirmed per-job GCS prefix |

The full COCO source revision is fb42856fbf2ecad4d1382679f0abb33cab9fc952.
Its manifest SHA-256 is
7ad63d7485289b36b218dd1b1577d48688cb79fabd6fdab1ba724afebff622fd.
Existing source/hash reports remain the authority for full reconstruction.
Individual manifest .dvc pointers would support Wendy's sibling-pointer data
fingerprint. Replace the broad data-folder ignore with output-specific rules in
a separately authorized DVC-publication task so pointers remain visible.
No pointer, ignore pattern for the existing datasets, or DVC remote was changed here.

The worker can retrieve public pinned weights directly. It requires outbound
HTTPS and local writable cache space. An isolated-network worker instead needs
the verified cache staged beforehand and a corresponding fetch-stage adaptation.
Use an attached workload/service identity for GCS. Keep credentials out of the
container and code bundle. The existing public DVC prefix does not currently
identify an MS3 snapshot, so dvc pull cannot be assumed to restore these MS3 data.

## Proposed commands after access/target/budget confirmation

From the repository root, on an authorized build host

```bash
# Proposed build and registry publication, not executed in this task.
docker build -f scripts/ms3/remote/Dockerfile -t "$IMAGE_TAG" .
docker push "$IMAGE_TAG"
# Set IMAGE_DIGEST_URI to the registry's resulting immutable image reference.
# Upload only after confirming BUCKET_PREFIX and authorization.
gcloud storage cp tmp/remote-handoff/textcaps-smoke100.tar "$BUNDLE_URI"
```

For an existing GPU VM/container host, after staging approved data and credentials

```bash
docker run --rm --gpus all \
  -v "$DATA_DIR:/data" -v "$CACHE_DIR:/cache" -v "$RESULTS_DIR:/results" \
  "$IMAGE_DIGEST_URI" run
```

For Vertex, render the job only after every required placeholder is confirmed

```bash
python scripts/ms3/remote/render_vertex_job.py \
  --image-uri "$IMAGE_DIGEST_URI" --machine-type "$MACHINE_TYPE" \
  --accelerator-type "$ACCELERATOR_TYPE" --service-account "$WORKER_SERVICE_ACCOUNT" \
  --bundle-uri "$BUNDLE_URI" --results-uri "$RESULTS_URI" \
  --disk-gb "$DISK_GB" --max-run-seconds "$APPROVED_TIMEOUT_SECONDS" --out vertex-smoke.json
# Proposed later submission. This creates billable work and is not executed here.
gcloud ai custom-jobs create --project=glimpse-512102 --region=us-central1 \
  --display-name=glimpse-ms3-four-model-smoke --config=vertex-smoke.json
```

The job renderer requires explicit machine, accelerator, service-account, disk,
image, storage and runtime values. It creates one worker replica and one GPU.
The remote application downloads DATA_BUNDLE_URI, verifies its checksum, stages
all pinned assets, and writes each model's outputs. With --results-uri it also
uploads available outputs in a finally block, including partial failure logs.

## Missing inputs and cost assumptions requiring confirmation

- Confirm the active project and region, authenticated principal, and usable
  existing GPU VM or Vertex CustomJob machine/accelerator combination.
- Confirm regional GPU quota/capacity, container registry/repository, worker
  service account, submission/actAs permissions, and bucket read/write access.
- Confirm bundle/results prefixes, bucket location and retention policy.
- Confirm machine host RAM, GPU memory and disk size. At least 32 GiB host RAM
  and 16 GiB GPU memory are planning estimates based on the local failure,
  not a measured remote minimum or proof of availability.
- Confirm maximum runtime, cancellation owner, spending cap/currency and retry
  policy. No dollar budget, runtime estimate for all four models, or price quote
  can be established from the repository. The renderer requires a timeout.
- Compute cost is the selected CPU/RAM plus GPU rate multiplied by elapsed
  fetch/load/evaluation time. Disk, registry storage/build execution and log
  retention can add costs. Stopping on failure does not undo charges already
  incurred. Same-machine smoke does not establish the full-benchmark runtime.
- Smoke input storage starts at 29.92 MiB, while pinned model weights total
  several GiB and CUDA image/wheel caches require additional space. Full TextCaps
  and COCO data, optional duplicate ZIPs and persistent model caches materially
  increase storage. Container build size is unmeasured. Confirm disk/storage
  quantities after the image build and the first remote smoke.
- Public source ingress may be free at the cloud provider but worker time still
  accrues. Cross-region GCS traffic, internet egress and downloads of results can
  incur charges. Check actual bucket/worker locations and current provider rates.

## Validation actually executed

- Metadata-only Linux dependency resolution passed for Python 3.12 / x86_64,
  including explicit CUDA wheel pins. No package was installed locally.
- Model-free remote plan command passed and Python syntax compilation passed.
- 32 tests passed, including 21 supplied evaluator tests and tests for tampered
  inventory detection, exact portable bundle contents and single-worker Vertex
  payload rendering with explicit timeout.
- No Docker build, authenticated cloud read, remote job, local model load, upload,
  commit or push was performed. Existing successful B/32 evidence is preserved.

Relevant official references

- https://docs.pytorch.org/get-started/previous-versions/
- https://cloud.google.com/vertex-ai/docs/training/create-custom-job
- https://cloud.google.com/vertex-ai/docs/training/configure-container-settings
