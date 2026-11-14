#!/usr/bin/env bash
# Deploy (or redeploy) the search API on Cloud Run with the index bundle $INDEX_URI.
# Re-running it with a new TAG or INDEX_URI creates a new revision and moves all
# traffic to it once it is healthy; the previous revision stays available for rollback.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/env.sh"

gcloud run deploy "$SERVICE" \
  --project "$PROJECT" --region "$REGION" \
  --image "$REGISTRY/search-service:$TAG" \
  --service-account "$SERVICE_ACCOUNT" \
  --set-env-vars "INDEX_URI=$INDEX_URI,GOOGLE_CLOUD_PROJECT=$PROJECT" \
  --cpu 2 --memory 4Gi --cpu-boost \
  --concurrency 8 --min-instances 0 --max-instances 3 --timeout 60 \
  --port 8080 \
  --allow-unauthenticated

URL="$(gcloud run services describe "$SERVICE" --project "$PROJECT" --region "$REGION" --format 'value(status.url)')"
echo
echo "Service: $URL"
echo "Docs:    $URL/docs"
echo "Try:     curl -s \"$URL/v1/search?q=a%20red%20double-decker%20bus&k=3\""
