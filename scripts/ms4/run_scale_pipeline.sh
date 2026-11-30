#!/usr/bin/env bash
# Embed the imported COCO 2017 splits and run the scale study, unattended.
#
#   nohup bash run_scale_pipeline.sh > pipeline.log 2>&1 &
#
# Runs on the cloud VM next to submit_scale_jobs.py. It waits for each split's
# manifest (written by ingest_coco2017.py), submits one Vertex AI job per shard
# on two lanes (the project's quota is one Spot T4 and one Spot V100 at a time),
# and when every shard is embedded it submits the scale study. A shard that
# already has a bundle is skipped, so the script can be started again after a
# failure. POWEROFF=1 shuts the VM down at the end.
set -u
cd "$(dirname "$0")"
export GLIMPSE_GIT_SHA="${GLIMPSE_GIT_SHA:-unknown}"
MANIFESTS=gs://glimpse-512102-data/datasets/manifests/ms4
PARTS=gs://glimpse-512102-data/indexes/ms4-parts
BUNDLE="${BUNDLE:-ms4-siglip-b16-r64-312k}"

log() { echo "$(date -u +%H:%M:%S) $*"; }

wait_manifest() {  # split
  until gcloud storage ls "$MANIFESTS/coco2017_$1.jsonl" > /dev/null 2>&1; do
    if grep -q "FAILED" ingest.log 2> /dev/null; then log "the import failed; no manifest for $1"; return 1; fi
    sleep 60
  done
}

wait_job() {  # job name -> 0 when it succeeded
  local state
  while true; do
    state=$(gcloud ai custom-jobs describe "$1" --region us-central1 --format='value(state)' 2> /dev/null | tail -1)
    case "$state" in
      JOB_STATE_SUCCEEDED) return 0 ;;
      JOB_STATE_FAILED | JOB_STATE_CANCELLED | JOB_STATE_EXPIRED) log "$1 ended as $state"; return 1 ;;
    esac
    sleep 45
  done
}

run_part() {  # split shard_size shard_index accelerator
  local split=$1 size=$2 index=$3 accelerator=$4 name out job attempt
  name=$(printf "coco2017_%s.part%02d" "$split" "$index")
  if gcloud storage ls "$PARTS/$name/bundle.json" > /dev/null 2>&1; then log "$name is already embedded"; return 0; fi
  wait_manifest "$split" || return 1
  for attempt in 1 2 3; do
    out=$(python3 submit_scale_jobs.py parts --split "$split" --shard-size "$size" --only "$index" \
      --accelerators "$accelerator" 2>&1)
    job=$(echo "$out" | sed -n 's/^submitted [^:]*: //p' | tail -1)
    if [ -n "$job" ]; then
      log "$name on $accelerator, attempt $attempt: $job"
      if wait_job "$job"; then log "$name embedded"; return 0; fi
    else
      log "$name could not be submitted (attempt $attempt): $out"
    fi
    sleep 180
  done
  log "$name failed three times"
  return 1
}

lane_t4() {
  run_part test2017 41000 0 NVIDIA_TESLA_T4 &&
    run_part train2017 38000 0 NVIDIA_TESLA_T4 &&
    run_part train2017 38000 2 NVIDIA_TESLA_T4 &&
    run_part unlabeled2017 41200 1 NVIDIA_TESLA_T4
}

lane_v100() {
  run_part train2017 38000 1 NVIDIA_TESLA_V100 &&
    run_part unlabeled2017 41200 0 NVIDIA_TESLA_V100 &&
    run_part unlabeled2017 41200 2 NVIDIA_TESLA_V100
}

log "pipeline start"
lane_t4 &
t4=$!
lane_v100 &
v100=$!
wait $t4
r_t4=$?
wait $v100
r_v100=$?
log "embedding lanes finished: t4=$r_t4 v100=$r_v100"

status=1
if [ $r_t4 -eq 0 ] && [ $r_v100 -eq 0 ]; then
  out=$(python3 submit_scale_jobs.py scale --name "$BUNDLE" 2>&1)
  echo "$out"
  job=$(echo "$out" | sed -n 's/^submitted [^:]*: //p' | tail -1)
  if [ -n "$job" ] && wait_job "$job"; then
    log "scale study finished: gs://glimpse-512102-data/indexes/$BUNDLE/scale_report.md"
    status=0
  else
    log "scale study did not finish"
  fi
fi
log "pipeline done with status $status"

if [ "${POWEROFF:-0}" = "1" ]; then
  while pgrep -f ingest_coco2017.py > /dev/null; do sleep 30; done
  log "powering off"
  sudo poweroff
fi
exit $status
