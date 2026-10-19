#!/usr/bin/env bash
# Create the Milestone 2 VM (idempotent). Requires an authenticated gcloud.
set -euo pipefail
PROJECT="${GCP_PROJECT_ID:-glimpse-512102}"
ZONE="${GCP_ZONE:-us-central1-a}"
NAME="${VM_NAME:-glimpse-dev}"
SA="glimpse-dev@${PROJECT}.iam.gserviceaccount.com"
HERE="$(cd "$(dirname "$0")" && pwd)"

if gcloud compute instances describe "$NAME" --project "$PROJECT" --zone "$ZONE" >/dev/null 2>&1; then
  echo "VM $NAME already exists"
else
  gcloud compute instances create "$NAME" \
    --project "$PROJECT" --zone "$ZONE" \
    --machine-type e2-standard-4 \
    --image-family ubuntu-2204-lts --image-project ubuntu-os-cloud \
    --boot-disk-size 60GB --boot-disk-type pd-balanced \
    --service-account "$SA" --scopes cloud-platform \
    --tags glimpse-web \
    --metadata-from-file startup-script="$HERE/vm-startup.sh"
fi
gcloud compute instances describe "$NAME" --project "$PROJECT" --zone "$ZONE" \
  --format="table(name,status,machineType.basename(),networkInterfaces[0].accessConfigs[0].natIP)"
