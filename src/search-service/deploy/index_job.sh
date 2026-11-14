#!/usr/bin/env bash
# Embed the photo collection with the fine-tuned model on a Vertex AI GPU and
# write the index bundle to $INDEX_URI.
#
#   bash src/search-service/deploy/index_job.sh              # all ~30k photos (~20-30 min on a Spot T4)
#   LIMIT=200 INDEX_NAME=smoke bash .../index_job.sh         # 200 photos per set, a few minutes
#
# The collection: the TextCaps training, development and official validation
# images plus COCO Karpathy 5K. Captions of the three held-out sets are used as
# queries to measure search quality at full scale (training captions are not,
# because the model has seen them).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/env.sh"
LIMIT="${LIMIT:-0}"
SPLITS="$BUCKET/datasets/textcaps/splits/ms3_seed42_58e3cac9/gcs"

cfg="$(mktemp)"
trap 'rm -f "$cfg"' EXIT
cat > "$cfg" <<YAML
workerPoolSpecs:
  - machineSpec:
      machineType: n1-standard-8
      acceleratorType: NVIDIA_TESLA_T4
      acceleratorCount: 1
    replicaCount: 1
    diskSpec:
      bootDiskType: pd-ssd
      bootDiskSizeGb: 100
    containerSpec:
      imageUri: $REGISTRY/search-indexer:$TAG
      args:
        - --checkpoint=$BUCKET/runs/$RUN/merged.pt
        - --model=$MODEL
        - --manifest=textcaps_train=$SPLITS/train.jsonl
        - --manifest=textcaps_dev=$SPLITS/development.jsonl
        - --manifest=textcaps_val=$BUCKET/datasets/manifests/textcaps_val.jsonl
        - --manifest=coco_karpathy5k=$BUCKET/datasets/manifests/coco_karpathy5k_test.jsonl
        - --eval-sources=textcaps_dev,textcaps_val,coco_karpathy5k
        - --out=$INDEX_URI
        - --limit=$LIMIT
        - --batch-size=256
        - --workers=32
      env:
        - name: GLIMPSE_IMAGE
          value: $REGISTRY/search-indexer:$TAG
        - name: GLIMPSE_GIT_SHA
          value: "$(git rev-parse HEAD 2>/dev/null || echo unknown)"
scheduling:
  strategy: SPOT
  timeout: 7200s
YAML

gcloud ai custom-jobs create --project "$PROJECT" --region "$REGION" \
  --display-name "index-$INDEX_NAME" --config "$cfg"

echo
echo "Follow it:  gcloud ai custom-jobs stream-logs <job name printed above>"
echo "Result:     $INDEX_URI/bundle.json  (throughput, HNSW recall and latency, search quality)"
