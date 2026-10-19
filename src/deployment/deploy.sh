#!/usr/bin/env bash
# Deploy the current checkout to the VM and start the stack there.
#   bash src/deployment/deploy.sh
# The VM uses its attached service account: no key file is copied.
set -euo pipefail
PROJECT="${GCP_PROJECT_ID:-glimpse-512102}"
ZONE="${GCP_ZONE:-us-central1-a}"
NAME="${VM_NAME:-glimpse-dev}"
SSH_USER="${VM_USER:-glimpse}"      # a Linux-valid login name (gcloud defaults to the local username)
BUCKET="${GCS_BUCKET:-glimpse-512102-data}"
REMOTE_DIR="~/glimpse"
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"

echo "==> packing repository"
TARBALL="$(mktemp -t glimpse-XXXX).tgz"
tar -C "$ROOT" --exclude ./data --exclude ./.git --exclude '*/.venv' --exclude '*/__pycache__' --exclude './docs/screenshots' -czf "$TARBALL" .

echo "==> copying to $NAME"
gcloud compute scp "$TARBALL" "$SSH_USER@$NAME:/tmp/glimpse.tgz" --project "$PROJECT" --zone "$ZONE" --quiet

echo "==> installing and starting"
gcloud compute ssh "$SSH_USER@$NAME" --project "$PROJECT" --zone "$ZONE" --quiet --command "
  set -e
  sudo usermod -aG docker \$USER >/dev/null 2>&1 || true
  mkdir -p $REMOTE_DIR && tar -xzf /tmp/glimpse.tgz -C $REMOTE_DIR
  cd $REMOTE_DIR
  mkdir -p data/raw secrets
  # .env without secrets (credentials come from the VM's service account); written once,
  # because the database password must stay what the Postgres volume was initialised with
  if ! [ -f .env ]; then
    sed -e 's#^SECRETS_DIR=.*#SECRETS_DIR=./secrets#' -e 's#^POSTGRES_PASSWORD=.*#POSTGRES_PASSWORD=glimpse_vm_'\$(openssl rand -hex 6)'#' .env.example > .env
  fi
  # raw library from the bucket, via the VM's own gcloud and attached service account
  # (the collector then sees the done marker and skips the rebuild)
  mkdir -p data/raw/library data/eval
  if ! [ -f data/raw/library/.collector-done.json ]; then
    gcloud storage rsync -r gs://$BUCKET/library/raw data/raw/library 2>&1 | tail -2
  fi
  echo library files on VM: \$(find data/raw/library -type f | wc -l)
  sudo docker compose up -d --build
  sudo docker compose ps
"
IP=$(gcloud compute instances describe "$NAME" --project "$PROJECT" --zone "$ZONE" --format="value(networkInterfaces[0].accessConfigs[0].natIP)")
echo "==> app:  http://$IP:3000"
echo "==> api:  http://$IP:8000/docs"
echo "==> mcp:  http://$IP:8080/mcp"
rm -f "$TARBALL"
