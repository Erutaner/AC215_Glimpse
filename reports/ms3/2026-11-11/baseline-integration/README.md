# Full baseline results and cloud-recovery integration

Current local integration of the supplied ms3-baseline-handoff-20261111 ZIP.

November 12 update: [the publication/Ji handoff](../../2026-11-12/publication/README.md)
records the existing shared TextCaps images, newly published Karpathy 5K and the
exact saved split ZIP with GCS-path copies. Those shared images remove the earlier
training-image transfer requirement below. Scientific interpretation is unchanged.
The cloud run completed November 12 UTC / November 11 Boston. This report
supersedes preparation-only readiness statements in older MS3 handoffs.

## Completed and verified

All **eight full baseline combinations** are present: four existing candidate
models on complete TextCaps development (2,196 images / 10,973 captions) and
MS2-compatible COCO 2014 Karpathy 5K (5,000 images / all 25,010 captions).
Four 100-image/500-caption smoke combinations are stored separately.

- [Full comparison CSV](comparison/comparison-full.csv) and
  [JSON](comparison/comparison-full.json): metrics/CIs, galleries, architecture,
  pretrained identity, fingerprints, timing, hardware and completion status.
- [Smoke comparison](comparison/comparison-smoke.csv): environment evidence only.
- [Unchanged incoming evidence](../baseline-results/README.md): original selected
  metric JSON/rank NPZ, examples, runtime/hardware, memory/process logs, source
  objects, job snapshots and original submitted code archive.
- [Local verification](verification.json) and
  [Ji's inputs and split audit](ji-inputs-and-split-audit.json).

The ZIP SHA-256 is
91bcafebb9c37525f3108dfadc70245a006d26ee5a66a0aa0f9289474429bb5d.
All 129 entries in its SHA256SUMS.json passed, with exact imported membership
(130 files including the checksum manifest). Imported files were preserved
byte-for-byte. The small original source TAR is retained as the reconciliation
base; it contains code/reports rather than datasets or weights. Incoming document
instructions were treated as handoff evidence; the user's integration request
sets the scope. No cloud actions in those documents/scripts were executed.

Each imported result was independently checked locally against the existing
manifest: counts, model/checkpoint/source assets, container digest, machine,
precision, seed 42, n_boot=1000, cache fingerprints, rank shape/type/range, and
caption_image alignment. Recall, MRR and medR were recomputed from saved ranks
using Wendy's metric summaries. Saved CI values were checked against source
comparison rows and their valid range; bootstrap was not rerun. Runtime records
attest finite normalized embeddings/actual tokenizer/activation checks; embeddings
were not loaded or regenerated. Examples were checked for manifest membership.

Cloud provenance from supplied terminal snapshots, not a fresh cloud query:
project ac215-508622, region us-central1, successful job 5316222635367989248;
7147498833847517184 cancelled and 7553667225240993792 failed. Result root:
gs://ac215-508622-ms3-eval/results/ms3-recovery-v1. selected-results.json retains
the exact source completion objects. Verified image:
us-central1-docker.pkg.dev/ac215-508622/ms3-eval/evaluator@sha256:b50cf09e03def9ab1212cb084283b0eb280e6de012da75ad04127ec4a9a7a990.
No live object-generation or current retained-resource inspection was performed.

## Baseline findings

Recall values below are percentages; exports retain fractions and saved 95% CIs.
Worker seconds are observed single-run elapsed time, excluding allocation and
asset downloads, and are not a controlled latency benchmark.

| Model | Dataset | T2I R@1 / 5 / 10 | I2T R@1 / 5 / 10 | Worker seconds |
|---|---|---|---|---:|
| CLIP B/32 | TextCaps dev | 54.32 / 75.10 / 82.20 | 73.09 / 89.57 / 93.03 | 98.5 |
| CLIP L/14 | TextCaps dev | 66.45 / 82.55 / 88.15 | 83.38 / 93.72 / 96.68 | 140.5 |
| OpenCLIP LAION B/32 | TextCaps dev | 63.75 / 81.14 / 86.61 | 78.37 / 91.21 / 95.31 | 58.5 |
| SigLIP B/16 | TextCaps dev | 73.73 / 87.70 / 91.84 | 87.11 / 95.58 / 97.68 | 64.9 |
| CLIP B/32 | COCO Karpathy 5K | 30.43 / 55.96 / 66.86 | 50.12 / 75.04 / 83.54 | 109.1 |
| CLIP L/14 | COCO Karpathy 5K | 36.52 / 61.02 / 71.12 | 56.38 / 79.32 / 86.66 | 213.1 |
| OpenCLIP LAION B/32 | COCO Karpathy 5K | 39.36 / 65.41 / 75.63 | 56.32 / 79.84 / 87.14 | 85.6 |
| SigLIP B/16 | COCO Karpathy 5K | 47.77 / 72.42 / 81.02 | 65.76 / 85.50 / 91.28 | 96.6 |

SigLIP has the highest point estimate for all six Recall metrics on both datasets.
This supports including SigLIP in fine-tuning comparisons; it does not establish
a final winner or require fine-tuning only one model. No paired significance tests
were supplied or run in this integration. Pretrained-data contamination remains
an interpretation limit. Smoke scores are excluded from these findings.

## Recovery fixes reconciled into executable source

The five inspected core runner/renderer/exporter/model/metric files matched the
submitted original source before integration. All evaluator Python sources remain
byte-identical to that source archive after integration. Existing local work was
retained; the old archive was never extracted over the checkout.

- remote_eval.py: optional nvidia-smi telemetry (disabled by default), with missing
  executable/timeouts recorded instead of aborting. Hardware is recorded through
  PyTorch. A real CUDA 32x32 tensor-matmul preflight runs in a short process before
  downloads; model workers remain separate and sequential.
- `pipeline` runs smoke then full on the same allocated worker, stopping on a
  failed phase. Model/data pairs still upload immediately, completion marker last,
  into unique attempt directories. No within-combination checkpointing or retries.
- Opt-in `--resume-completed` validates matching completed combinations and writes
  a reuse receipt. Image digest, model assets, manifest, seed, precision, batch,
  bootstrap configuration, hardware, cache checks and actual saved ranks must
  match. Earliest valid path order decides reuse, never score. Invalid/partial
  attempts are rerun from their beginning. This is stricter than the cloud patch's
  nonempty-NPZ existence check. It is deliberately restricted to these baselines.
- render_vertex_job.py preserves NVIDIA runtime PATH/LD_LIBRARY_PATH prefixes and
  compute,utility driver capabilities using the recorded /bin/sh startup style.
  `--phase both` supports the same-worker sequence and a 5-hour default job bound.
  A SHA-256-pinned runner overlay supports the existing immutable image without
  rebuilding it; the renderer rejects that known old image without an overlay.
  Source-file SHA is recorded in new runtime outputs. No overlay was uploaded.
- verify_imported_baselines.py and audit_saved_splits.py provide repeatable,
  model-free evidence checks. Exporter behavior remains separate for smoke/full.
  .gitignore only adds a narrow exception for these reviewed baseline worker logs.

QuickGELU mappings, model-specific transforms/tokenizers, FP32 parameters with
CUDA FP16 autocast and FP32 normalized embeddings, fixed galleries, metrics,
strict-greater ties/best-positive i2t ranks, seed, saved splits, memory-efficient
image validator, environment/lock and DVC remotes are unchanged. Linux guard
continues to use actual available/cgroup RAM, not Linux commit ratios.

The package documents successful recovery, but its early failed-job snapshot
contains only a generic worker-exit error. This integration does not claim an
independently proven single cause for the initial cloud failure.

## Exact inputs Ji needs

All paths are relative to MS3/AC215-Glimpse. The JSONL image paths resolve relative
to each manifest directory, so preserve the data/textcaps layout.

| Purpose | Saved file | Images / captions |
|---|---|---:|
| Fine-tuning training | data/textcaps/manifests/train.jsonl | 19,757 / 98,701 |
| Development/tuning evaluation | data/textcaps/manifests/development.jsonl | 2,196 / 10,973 |
| Membership/seed authority | reports/ms3/split_ids.json | seed 42, saved IDs |
| Training and development images | data/textcaps/images/train_images/ | transfer only referenced images |
| Cross-dataset evaluation | data/coco_karpathy5k/coco_karpathy5k_test.jsonl and images/ | 5,000 / 25,010 |
| Reserved final evaluation | data/textcaps/manifests/official_val.jsonl and its referenced images | 3,166 / 15,808 |

Training-manifest SHA-256:
c9de8493161f47f8ec1866f9695a23267ec9c56df5d0513387f00c91ac4ede64.
Development-manifest SHA-256:
89a57d55f83197f860e4eb44eaa1db5f8f17dfeb0f21dda80f30df3093c70f8e.
Split-ID SHA-256:
58e3cac9d82bcb143ee84d7e1cfced050adce2fcee6b2fdda3c3314de63ac86b.
The machine-readable split audit records all other identities.

Existing split code/tests keep every image and all captions together. The current
saved-file audit additionally confirms the train/dev union equals official_train,
all saved IDs agree, record captions/caption_meta match official training records,
and smoke is a dev subset. Across train/dev/final there are **zero overlapping
image IDs and zero shared successful-decode SHA-256 values**. Hash evidence is
from the preserved validation ledger; images were not decoded or re-hashed again.
This establishes ID/exact-byte disjointness under that evidence, not absence of
near duplicates. No completed Wendy dHash audit was found; run/review that before
fine-tuning in an appropriately bounded environment.

Use train.jsonl for training. official_train.jsonl includes development membership
and is retained for provenance, not this fine-tuning training input. Membership
remains marked tentative pending team ratification; do not regenerate it silently.
The existing full-evaluation TAR contains development/COCO images only. November 12
verified cloud update: all TextCaps training images already exist under
gs://glimpse-512102-data/datasets/textcaps/train_images/.
Ji now needs the exact saved manifest ZIP described in the publication handoff;
its GCS copies reuse those images. No new training-image upload is required.
Karpathy 5K is published at gs://glimpse-512102-data/datasets/coco/karpathy5k/;
publication.json there records provenance/checksums. Its GCS-image manifest is
gs://glimpse-512102-data/datasets/manifests/coco_karpathy5k_test.jsonl.
All 5,000 images and 25,010 captions were preserved; existing COCO val2017 was
not changed. Official TextCaps validation remains reserved and untouched.

## Remaining fine-tuning evaluation

Ji should provide each candidate's exact base model, training manifest/split hash,
training settings/seed and a compatible merged checkpoint with checksum. Wendy's
existing evaluate/run_eval checkpoint interface supports merged weights and
fingerprints them. The recovered remote entry point remains baseline-only; its
reuse validator intentionally rejects fine-tuned checkpoints. A small reviewed
checkpoint-aware remote invocation will be needed for automated fine-tuned runs.

Use Wendy's evaluator for the fine-tuned and base models: same complete development
and COCO galleries, all captions, slice metadata, model-specific transforms and
tokenizers, precision, seed 42 and n_boot=1000, cache disabled, sequential processes
on comparable T4/n1-highmem-8 hardware. Retain per-query ranks and resource/runtime
records. Wendy's compare function can then run paired image-cluster comparisons
against the corresponding baselines. Agree primary metric, practically meaningful
improvement, multiplicity handling if several models are tested, and acceptable
runtime/resource tradeoffs before final selection. Freeze the selected model
before the agreed official-validation evaluation. This task neither trains nor
selects a final model.

## Reproduction and review

Executed locally in native Windows PowerShell using the existing .venv:

```powershell
.\.venv\Scripts\python.exe scripts/ms3/remote/verify_imported_baselines.py
.\.venv\Scripts\python.exe scripts/ms3/audit_saved_splits.py
.\.venv\Scripts\python.exe scripts/ms3/remote/export_comparison.py --results-root reports/ms3/2026-11-11/baseline-results/results --out-dir reports/ms3/2026-11-11/baseline-integration/comparison
.\.venv\Scripts\python.exe -m pytest tests src/glimpse-eval/tests -q
```

68 tests passed, including resume/config/partial-artifact rejection, optional
telemetry failure, preflight failure before downloads, same-worker phase gate,
completion-last uploads, job overlay/path settings, imported-rank verification
against manifests and saved split/exact-hash overlap. No real CUDA preflight,
model inference, environment installation, dataset download, image decoding,
container rebuild or cloud mutation occurred during integration.

The refreshed small source/evidence bundle contains imported ranks and provenance,
but excludes datasets/weights and the large local decode ledger. Its two checks
that require saved local manifests/that ledger explicitly skip when those inputs
are absent; all 68 tests actually ran and passed in this existing checkout.

Future job rendering, **not execution authorization**, using the already verified
image and a reviewed, separately uploaded remote_eval.py object:

```bash
IMAGE='us-central1-docker.pkg.dev/ac215-508622/ms3-eval/evaluator@sha256:b50cf09e03def9ab1212cb084283b0eb280e6de012da75ad04127ec4a9a7a990'
# Supply an immutable GCS object for reviewed runner code, plus its exact hash.
RUNNER_SHA=$(sha256sum scripts/ms3/remote/remote_eval.py | cut -d' ' -f1)
python3 scripts/ms3/remote/render_vertex_job.py --image-uri "$IMAGE" \
  --service-account glimpse-eval-worker@ac215-508622.iam.gserviceaccount.com \
  --bundle-uri gs://ac215-508622-ms3-eval/inputs/d0423789d1d29dfa-full-evaluation.tar \
  --smoke-bundle-uri gs://ac215-508622-ms3-eval/inputs/0afe09d5f5d201c0-textcaps-smoke100.tar \
  --results-uri gs://ac215-508622-ms3-eval/results/ms3-recovery-v1 \
  --phase both --resume-completed --runner-uri "$REVIEWED_RUNNER_URI" \
  --runner-sha256 "$RUNNER_SHA" --out vertex-reviewed-resume.json
```

The renderer downloads only the specified code object, verifies its bytes before
replacing the runner inside the ephemeral worker and retains the image's matching
inventories. Do not submit this simply to repeat the completed baselines. A new
image built later would have a different digest and intentionally not reuse these
baseline results through the exact-image resume check.

Before committing/pushing: review the runner/renderer and integration tests,
inspect the imported source provenance/full comparison, and choose the intended
MS3 files to stage. Much earlier preparation is still untracked on ms3-preparation;
review that full scope instead of blindly staging the checkout. git diff alone
does not show untracked code. Review changes.patch and review-inventory.json.
No files were staged, committed or pushed. Remaining scientific work is the
bounded near-duplicate audit, training-data handoff, fine-tuned checkpoints and
their matched evaluations/selection decisions described above.
