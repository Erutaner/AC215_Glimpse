#!/usr/bin/env bash
# Build the search-service (Cloud Run) and search-indexer (Vertex AI) images on
# Cloud Build and push them to Artifact Registry. Takes about 10 minutes.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/env.sh"
SRC="$(dirname "$HERE")"

if [ ! -f "$SRC/uv.lock" ]; then
  echo "uv.lock is missing: run 'cd src/search-service && uv lock' first (or 'make lock')." >&2
  exit 1
fi

if [ "${BUILDER:-cloud}" = "local" ]; then
  # Fallback when Cloud Build is not available to this account (it returned
  # PERMISSION_DENIED for us): build for linux/amd64 with local Docker and push.
  # Needs `gcloud auth configure-docker us-central1-docker.pkg.dev`.
  docker buildx build --platform linux/amd64 --push -t "$REGISTRY/search-service:$TAG" -f "$SRC/Dockerfile" "$SRC"
  docker buildx build --platform linux/amd64 --push -t "$REGISTRY/search-indexer:$TAG" -f "$SRC/Dockerfile.indexer" "$SRC"
else
  gcloud services enable cloudbuild.googleapis.com artifactregistry.googleapis.com run.googleapis.com \
    --project "$PROJECT"

  gcloud builds submit "$SRC" \
    --project "$PROJECT" --region "$REGION" \
    --config "$SRC/cloudbuild.yaml" \
    --substitutions "_REGISTRY=$REGISTRY,_TAG=$TAG" \
    --service-account "projects/$PROJECT/serviceAccounts/$SERVICE_ACCOUNT"
fi

echo
echo "built $REGISTRY/search-service:$TAG"
echo "built $REGISTRY/search-indexer:$TAG"
