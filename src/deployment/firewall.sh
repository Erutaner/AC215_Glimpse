#!/usr/bin/env bash
# Open the app ports for VMs tagged glimpse-web (idempotent).
set -euo pipefail
PROJECT="${GCP_PROJECT_ID:-glimpse-512102}"
if gcloud compute firewall-rules describe glimpse-web --project "$PROJECT" >/dev/null 2>&1; then
  echo "firewall rule glimpse-web already exists"
else
  gcloud compute firewall-rules create glimpse-web --project "$PROJECT" \
    --direction INGRESS --action ALLOW --rules tcp:3000,tcp:8000,tcp:8080 \
    --target-tags glimpse-web --source-ranges 0.0.0.0/0 \
    --description "Glimpse app (3000), API (8000), MCP (8080)"
fi
