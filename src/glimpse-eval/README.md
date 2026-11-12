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
| Multi-positive retrieval metrics | `metrics.py` | COCO and TextCaps have five captions per image. Text-to-image has one correct image per caption; image-to-text counts the best of five correct captions. Recall@1/5/10, MRR and median rank in both directions, computed in chunks so 5k images x 25k captions fits in memory. |
| One encoder interface | `models.py` | CLIP, OpenCLIP and SigLIP use different preprocessing and tokenizers. Each model loads its own, returns L2-normalised vectors, and can load a fine-tuned checkpoint. |
| Confidence intervals | `stats.py` | A cluster bootstrap resamples images, not captions, because the five captions of one image succeed or fail together. Resampling captions would give intervals about sqrt(5) too narrow. |
| Paired significance test | `stats.py` | Both models are resampled on the same images, so "fine-tuned beats zero-shot by 3 points" comes with a 95% interval and a p-value. |
| Slice analysis | `prepare.py`, `cli.py` | Every caption can carry tags (`caption_meta`). For TextCaps, `mentions_text` marks captions that name text visible in the image, using the TextVQA OCR tokens. Metrics and paired tests are reported per slice. |
| Leakage check | `leakage.py` | Flags eval images that also appear in the fine-tuning set, as exact copies (SHA-256) or near copies (64-bit dHash, Hamming distance <= 4). `--fail-on-leak` makes CI fail. |
| Embedding cache | `cache.py` | Vectors are cached under a key built from the model fingerprint (architecture, weights, checkpoint hash, library version) and the data fingerprint (the DVC md5 of the manifest). A new model or data version can never reuse stale vectors. Works with a local folder or a `gs://` path. |
| Experiment tracking | `tracking.py` | Each evaluation is a W&B run (job type `eval`) with metrics, intervals, slices and throughput; each comparison is a run of type `compare`. |

## Install

```bash
uv sync --extra models --extra tracking      # real models + W&B
uv sync                                       # metrics and tests only (no torch)
uv run pytest                                 # 21 tests, CPU, under a second
```

## 1. Prepare the evaluation sets

The manifest format is JSONL, one line per image:
`{"image_id", "image", "captions": [...], "caption_meta": [{...}, ...]}`.
Image paths can be local or `gs://`.

**COCO 5k** (val2017 images, five captions each):

```bash
# http://images.cocodataset.org/zips/val2017.zip
# http://images.cocodataset.org/annotations/annotations_trainval2017.zip
glimpse-eval prepare-coco --captions annotations/captions_val2017.json \
  --images-dir gs://glimpse-data/coco/val2017 --out data/coco5k.jsonl
```

**TextCaps** (val split for evaluation, train split for Ji's fine-tuning):

```bash
# https://dl.fbaipublicfiles.com/textvqa/data/textcaps/TextCaps_0.1_val.json
# https://dl.fbaipublicfiles.com/textvqa/data/TextVQA_Rosetta_OCR_v0.2_val.json
# https://dl.fbaipublicfiles.com/textvqa/images/train_val_images.zip
glimpse-eval prepare-textcaps --captions TextCaps_0.1_val.json \
  --ocr TextVQA_Rosetta_OCR_v0.2_val.json \
  --images-dir gs://glimpse-data/textvqa/train_images --out data/textcaps_val.jsonl
```

Then `dvc add data/*.jsonl`. Results record the DVC md5, so every number
points at an exact data version.

## 2. Compare the candidate base models

```bash
for m in clip-vit-b32 clip-vit-l14 openclip-vit-b32-laion2b siglip-vit-b16; do
  for d in coco5k textcaps_val; do
    glimpse-eval evaluate --model $m --manifest data/$d.jsonl --wandb
  done
done
```

Each run prints a table like this and writes `results/<model>__<dataset>.json`
plus the per-query ranks (`.npz`):

```
clip-vit-b32 on textcaps_val  (3166 images, 15830 captions, data dvc:...)
                            R@1                     R@5   ...
text -> image         xx.xx [xx.xx, xx.xx]   xx.xx [xx.xx, xx.xx]
image -> text         ...
  t2i [mentions_text=False]  ...
  t2i [mentions_text=True]   ...
Values in %, 95% cluster-bootstrap CI in brackets.
```

`timing_s.images_per_s` in the JSON gives encoding throughput, so the choice
can weigh accuracy against speed.

## 3. Check a fine-tuned model

```bash
# no fine-tuning image may appear in an eval set
glimpse-eval leakage --train data/textcaps_train.jsonl \
  --eval data/textcaps_val.jsonl data/coco5k.jsonl --fail-on-leak

# score the fine-tuned weights (LoRA merged into a state dict)
glimpse-eval evaluate --model clip-vit-b32 --checkpoint gs://glimpse-models/clip-b32-textcaps-lora.pt \
  --tag clip-b32-ft --manifest data/textcaps_val.jsonl --wandb

# is the gain real, and is it in the text-in-image slice?
glimpse-eval compare results/clip-b32-ft__textcaps_val.json results/clip-vit-b32__textcaps_val.json --wandb
```

`compare` reports, for every metric overall and per slice: both scores, the
difference, its 95% interval and a p-value, with `*` on significant rows. Run
it on COCO too: a significant drop there means the model forgot general
knowledge while learning text.

## Docker

```bash
docker build -t glimpse-eval .
docker run --rm -v $PWD/data:/data -v $PWD/results:/results -v $HOME/.cache/glimpse:/cache \
  -e WANDB_API_KEY glimpse-eval evaluate --model clip-vit-b32 \
  --manifest /data/textcaps_val.jsonl --out-dir /results --wandb
```

The image installs CPU torch. On a GPU machine, use the training image and
`pip install -e .`; the code picks CUDA and float16 automatically.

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
