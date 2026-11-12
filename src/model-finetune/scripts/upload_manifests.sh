#!/usr/bin/env bash
# Stage 3 of the fine-tuning data: publish the manifests and the training pack
# to the bucket, where the training job and glimpse-eval read them.
#
#   BUCKET=gs://glimpse-512102-data bash scripts/upload_manifests.sh
#
# The manifests are also tracked with DVC in the repository (data/finetune/),
# see the README; the bucket copy is what running jobs download.
set -euo pipefail

BUCKET="${BUCKET:-gs://glimpse-512102-data}"
PREFIX="${PREFIX:-datasets}"
WORK="${WORK:-$HOME/ms3-data}"
OUT="$WORK/out"

gcloud storage cp "$OUT"/manifests/*.jsonl "$BUCKET/$PREFIX/manifests/"
gcloud storage cp "$OUT"/packs/*.tar "$OUT"/packs/*.tar.json "$BUCKET/$PREFIX/packs/"
gcloud storage ls -l "$BUCKET/$PREFIX/manifests/" "$BUCKET/$PREFIX/packs/"
echo "STAGE3_DONE"
