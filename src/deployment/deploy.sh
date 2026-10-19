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
  # .env without secrets: credentials come from the VM's service account
  sed -e 's#^SECRETS_DIR=.*#SECRETS_DIR=./secrets#' -e 's#^POSTGRES_PASSWORD=.*#POSTGRES_PASSWORD=glimpse_vm_'\$(openssl rand -hex 6)'#' .env.example > .env
  # raw library from the bucket (the collector then sees it is complete and skips the rebuild)
  if ! [ -f data/raw/library/.collector-done.json ]; then
    sudo docker run --rm -v \$PWD/data:/data gcr.io/google.com/cloudsdktool/google-cloud-cli:slim \
      gcloud storage cp -r gs://$BUCKET/library/raw/ /data/raw/library_tmp/ >/dev/null && \
      sudo mv data/raw/library_tmp/raw data/raw/library 2>/dev/null || sudo mv data/raw/library_tmp data/raw/library
    sudo chown -R \$USER:\$USER data
  fi
  sudo docker compose up -d --build
  sudo docker compose ps
"
IP=$(gcloud compute instances describe "$NAME" --project "$PROJECT" --zone "$ZONE" --format="value(networkInterfaces[0].accessConfigs[0].natIP)")
echo "==> app:  http://$IP:3000"
echo "==> api:  http://$IP:8000/docs"
echo "==> mcp:  http://$IP:8080/mcp"
rm -f "$TARBALL"
