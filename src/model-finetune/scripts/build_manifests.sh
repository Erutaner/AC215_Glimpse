#!/usr/bin/env bash
# Stage 2 of the fine-tuning data: manifests and the resized training pack.
#
# Needs the files that fetch_datasets.sh left in $WORK/raw and a Python
# environment with pillow, numpy and glimpse-eval, for example:
#
#   docker run --rm -v $HOME/ms3-data:/work -v $PWD/src:/src -w /src/model-finetune \
#     -e WORK=/work python:3.12-slim bash -c \
#     "pip install -q numpy pillow && pip install -q --no-deps /src/glimpse-eval && bash scripts/build_manifests.sh"
#
# Outputs, in $WORK/out:
#   manifests/textcaps_train.jsonl   21,953 images, five captions each (fine-tuning)
#   manifests/textcaps_val.jsonl      3,166 images (evaluation; the official test captions are not public)
#   manifests/coco5k.jsonl            5,000 images (evaluation: did the model forget general photos?)
#   packs/textcaps_train_336.tar      the training images, short side 336 px
#
# Image paths in the manifests point at the bucket, so the same files work on
# any machine. Upload the outputs with upload_manifests.sh.
set -euo pipefail

BUCKET="${BUCKET:-gs://glimpse-512102-data}"
PREFIX="${PREFIX:-datasets}"
WORK="${WORK:-$HOME/ms3-data}"
RAW="$WORK/raw"
OUT="$WORK/out"
mkdir -p "$OUT/manifests" "$OUT/packs"

glimpse-eval prepare-textcaps \
  --captions "$RAW/TextCaps_0.1_train.json" --ocr "$RAW/TextVQA_Rosetta_OCR_v0.2_train.json" \
  --images-dir "$BUCKET/$PREFIX/textcaps/train_images" --out "$OUT/manifests/textcaps_train.jsonl"
glimpse-eval prepare-textcaps \
  --captions "$RAW/TextCaps_0.1_val.json" --ocr "$RAW/TextVQA_Rosetta_OCR_v0.2_val.json" \
  --images-dir "$BUCKET/$PREFIX/textcaps/train_images" --out "$OUT/manifests/textcaps_val.jsonl"
glimpse-eval prepare-coco \
  --captions "$RAW/annotations/captions_val2017.json" \
  --images-dir "$BUCKET/$PREFIX/coco/val2017" --out "$OUT/manifests/coco5k.jsonl"

wc -l "$OUT"/manifests/*.jsonl

python -m app.pack --manifest "$OUT/manifests/textcaps_train.jsonl" --images-dir "$RAW/train_images" \
  --out "$OUT/packs/textcaps_train_336.tar" --short-side 336 --workers "$(nproc)"

echo "STAGE2_DONE"
