# glimpse-eval

Original evaluation framework supplied by **Wendy Wang** for AC215 Glimpse MS3.
This repository contains the team's reviewed adaptations; Wendy remains the
framework owner. See [attribution and modifications](ATTRIBUTION.md).

MS3 uses **COCO 2014 Karpathy 5K test** from the same Hugging Face parquet source
as MS2, `nlphuji/mscoco_2014_5k_test_image_text_retrieval`. The repository-level
adapter `scripts/ms3/prepare_coco_karpathy.py` preserves all 25,010 captions for
5,000 images, including ten six-caption images. Its manifest is
`data/coco_karpathy5k/coco_karpathy5k_test.jsonl`. Paths resolve relative to that
manifest. Use the complete 5,000-image gallery for comparable runs. Provenance,
source revisions and checksums are recorded under `reports/ms3/2026-11-11/`.
The val2017 converter/example below describes a separate dataset protocol.

The evaluation framework behind every model decision in Glimpse. It answers
three questions with numbers:

1. **Which base model should we use?** Score CLIP, OpenCLIP and SigLIP on the
   same data with the same metrics.
2. **Did fine-tuning help, and is the gain real?** Compare two models on the
   same queries with a paired significance test.
3. **Did it help where we claimed?** Break results down by slice, for
   example TextCaps captions that mention text in the photo.

## What it does

| Part | Module | Why it matters |
|---|---|---|
| Multi-positive retrieval metrics | `metrics.py` | COCO and TextCaps have multiple captions per image. Text-to-image has one correct image per caption; image-to-text uses the best-scored correct caption. Recall@1/5/10, MRR and median rank in both directions, computed in chunks so 5k images x 25k captions fits in memory. |
| One encoder interface | `models.py` | CLIP, OpenCLIP and SigLIP use different preprocessing and tokenizers. Each model loads its own, returns L2-normalised vectors, and can load a fine-tuned checkpoint. |
| Confidence intervals | `stats.py` | A cluster bootstrap resamples images, not captions, because the five captions of one image succeed or fail together. Resampling captions would give intervals about sqrt(5) too narrow. |
| Paired significance test | `stats.py` | Both models are resampled on the same images, so "fine-tuned beats zero-shot by 3 points" comes with a 95% interval and a p-value. |
| Slice analysis | `prepare.py`, `cli.py` | Every caption can carry tags (`caption_meta`). For TextCaps, `mentions_text` marks captions that name text visible in the image, using the TextVQA OCR tokens. Metrics and paired tests are reported per slice. |
| Leakage check | `leakage.py` | Flags eval images that also appear in the fine-tuning set, as exact copies (SHA-256) or near copies (64-bit dHash, Hamming distance <= 4). `--fail-on-leak` makes CI fail. |
| Embedding cache | `cache.py` | Vectors are cached under a key built from the model fingerprint (architecture, weights, checkpoint hash, library version) and the data fingerprint (a sibling DVC md5 when present, otherwise the manifest SHA-256 prefix). A new model or data version can never reuse stale vectors. Works with a local folder or a `gs://` path. |
| Experiment tracking | `tracking.py` | Each evaluation is a W&B run (job type `eval`) with metrics, intervals, slices and throughput; each comparison is a run of type `compare`. |

## Install

```bash
uv sync --extra models --extra tracking      # real models + W&B
uv sync                                       # metrics and tests only (no torch)
uv run pytest                                 # 21 tests, CPU, under a second
```

## 1. Use the published saved inputs

Commands in this section run from the **repository root**, with glimpse-eval
already installed in the intended environment. Do not regenerate saved splits.
The [publication handoff](../../reports/ms3/2026-11-12/publication/README.md)
records exact hashes and shared storage locations; the
[baseline comparison](../../reports/ms3/2026-11-11/baseline-integration/README.md)
records verified results. SigLIP is the leading baseline, with final selection
awaiting fine-tuned comparisons.

| Purpose | Saved manifest (repository-relative) | Images / captions |
|---|---|---:|
| Fine-tuning training | data/textcaps/manifests/train.jsonl | 19,757 / 98,701 |
| Development/tuning | data/textcaps/manifests/development.jsonl | 2,196 / 10,973 |
| Cross-dataset evaluation | data/coco_karpathy5k/coco_karpathy5k_test.jsonl | 5,000 / 25,010 |
| Reserved final evaluation | data/textcaps/manifests/official_val.jsonl | 3,166 / 15,808 |

Membership authority: `reports/ms3/split_ids.json` (seed 42; team ratification
still pending). Keep every image and all captions together. The shared original
`textcaps_train.jsonl` includes development images and must not be used wholesale
for this fine-tuning split. Official validation is reserved, not a routine tuning
or candidate-comparison input.

`tmp/remote-handoff/ji-textcaps-inputs.zip` and all seven contained files are
published under
`gs://glimpse-512102-data/datasets/textcaps/splits/ms3_seed42_58e3cac9/`.
Publication was verified against local sizes and MD5 checksums, as confirmed
by Romy. ZIP SHA-256:
`304fc60543a5d1fe811a61515fb0cb8e482d29f6a6ed51679e3344aec4922fc7`.
The ZIP contains exact original train/development manifests and split IDs, plus
GCS-image-path copies and separate hashes. Shared
images already exist at `gs://glimpse-512102-data/datasets/textcaps/train_images/`.
The Karpathy manifest is published at
`gs://glimpse-512102-data/datasets/manifests/coco_karpathy5k_test.jsonl`; its
publication provenance/checksums are in
`gs://glimpse-512102-data/datasets/coco/karpathy5k/publication.json`.
The TextCaps split publication above is separate from the shared image and
Karpathy locations.

**Baseline comparison fingerprints:** use the unchanged original development
and Karpathy manifests above, with the existing full-evaluation bundle/layout,
for fine-tuned comparisons against saved baseline results. The original TextCaps
manifests in Ji's ZIP preserve their bytes. GCS-image-path copies preserve IDs,
captions, metadata and ordering, but change manifest bytes/fingerprints. Wendy's
`compare` rejects different dataset fingerprints; do not relabel saved results
or mix manifest variants. Fingerprints use a sibling DVC MD5 when present,
otherwise the manifest SHA-256 prefix. Adding a DVC sidecar also changes fingerprint
identity, so do not run a blanket `dvc add` over these saved comparison manifests.

## 2. Published baseline execution

The baselines are already complete; these are reproduction references, not a
request to rerun them. Inspect the model-free plan from the repository root:

```bash
python scripts/ms3/remote/remote_eval.py plan --phase full
```

On an authorized Linux CUDA worker with the validated inputs staged under /data,
the published runner uses all four models, each in a separate process:

```bash
python scripts/ms3/remote/remote_eval.py run --phase full --data-root /data \
  --cache-root /cache/huggingface --out-dir /results --batch-size 8
```

It uses the complete development and Karpathy galleries, seed 42, deterministic
settings, 1,000 bootstrap samples, one loader thread, CUDA FP16 autocast with FP32
parameters/normalized embeddings and no embedding cache. Full metrics include
Recall@1/5/10, MRR, median rank and supported CIs/slices. Keep the fixed 100-image
smoke results separate. See the baseline handoff for Vertex job rendering,
verified image/runner overlay, immediate uploads and optional completed-result
reuse; this command alone does not submit a cloud job or configure uploads.

## 3. Fine-tuned evaluation interface (remaining work)

The near-duplicate audit remains pending. The leakage CLI accepts the saved
training manifest and development/COCO evaluation manifests:

```bash
glimpse-eval leakage --train data/textcaps/manifests/train.jsonl \
  --eval data/textcaps/manifests/development.jsonl data/coco_karpathy5k/coco_karpathy5k_test.jsonl \
  --fail-on-leak
```

This audit decodes images; plan its resources before running it. It was not run
as part of this documentation update. Reserved official validation also needs
the agreed leakage review before final evaluation.

The following illustrates the evaluator's checkpoint CLI, not completed training
or a full replacement for the published worker configuration. Supply a compatible
merged state dict at a **local file path**; the loader uses torch.load and does
not fetch a gs:// checkpoint. CLIP B/32 below is an interface example, not an
agreed choice of the sole fine-tuning candidate.

```bash
glimpse-eval evaluate --model clip-vit-b32 --checkpoint /checkpoints/clip-b32-merged.pt \
  --tag clip-b32-ft --manifest data/textcaps/manifests/development.jsonl \
  --device cuda --batch-size 8 --seed 42 --n-boot 1000 --no-cache --out-dir results/finetuned

glimpse-eval compare results/finetuned/clip-b32-ft__development.json \
  reports/ms3/2026-11-11/baseline-results/results/full/textcaps-dev/clip-vit-b32/REMOTE-BASELINE-clip-vit-b32__development.json \
  --seed 42 --n-boot 10000 --out results/finetuned/paired-development.json
```

The CLI has no loader-thread flag and its seed option controls bootstrap sampling;
reviewed fine-tuning orchestration must also set the published deterministic Torch
settings and one loader thread through `run_eval(..., encoder_kwargs=...)`, as
the baseline runner does. That runner currently validates base checkpoints only;
checkpoint-aware remote orchestration is unfinished. Evaluate fine-tuned models
on the same complete Karpathy gallery too and retain ranks/provenance. Paired
comparisons report differences, CIs and p-values; a measured drop supports a
cross-dataset regression finding, not by itself a causal claim of forgetting.
Primary selection criteria and the final model remain team decisions.

## Separate protocol: original val2017 converter examples

These are generic converter examples, **not** the published MS3 Karpathy 5K
protocol. Existing COCO val2017 was not changed. The TextCaps conversion example
illustrates preparing official validation; it does not authorize using that set
for tuning or rebuilding the saved train/development split.

```bash
glimpse-eval prepare-coco --captions annotations/captions_val2017.json \
  --images-dir /datasets/coco/val2017 --out data/coco_val2017_separate.jsonl

glimpse-eval prepare-textcaps --captions TextCaps_0.1_val.json \
  --ocr TextVQA_Rosetta_OCR_v0.2_val.json \
  --images-dir /datasets/textcaps/train_images --out data/textcaps_official_val_separate.jsonl
```

## Docker (generic CPU example; separate from published GPU execution)

Run these generic container commands from `src/glimpse-eval`, with the saved
data layout mounted under /data. They do not reproduce the published GPU run.

```bash
docker build -t glimpse-eval .
docker run --rm -v "$PWD/../../data:/data" -v "$PWD/../../results:/results" -v $HOME/.cache/glimpse:/cache \
  -e WANDB_API_KEY glimpse-eval evaluate --model clip-vit-b32 \
  --manifest /data/textcaps/manifests/development.jsonl --out-dir /results \
  --seed 42 --n-boot 1000 --batch-size 8 --no-cache --wandb
```

The generic image installs CPU torch. For the published CUDA-capable setup use
`../../scripts/ms3/remote/Dockerfile` and the reviewed handoff: it explicitly
bypasses the package's Linux CPU-wheel rule. No rebuild or installation is needed
for this documentation update.

## Design notes

- **Ties**: only items scored strictly higher than the correct one push it
  down, so an exact tie favours the correct answer. Ties are rare with float
  similarities.
- **Bootstrap**: 1,000 resamples for intervals in `evaluate`, 10,000 for
  `compare` p-values; fixed seeds make every run reproducible.
- **Slices without OCR**: when no OCR file is given, `mentions_text` falls
  back to a lexical rule (quotes, digits, words such as "says" or "logo").
  `caption_meta.slice_source` records which rule produced each flag.
- **Adding a model**: any open_clip model works as `open_clip:<arch>:<tag>`;
  other libraries plug in with `models.register(name, factory)`.
