#!/usr/bin/env bash
# Build the images the cluster runs and push them to Artifact Registry.
#
#   src/deployment/gke/build.sh                     # every image, tag = short SHA of HEAD
#   src/deployment/gke/build.sh v1                  # every image, tag = v1
#   src/deployment/gke/build.sh v1 frontend         # only the named images
#
# Builds run on Cloud Build, so nothing large is built or uploaded from a laptop.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../../.." && pwd)"
. "$HERE/env.sh"
TAG="${1:-$(git -C "$ROOT" rev-parse --short HEAD)}"

ONLY=" ${*:2} "
for pair in $IMAGES; do
  image="${pair%%=*}"; folder="${pair#*=}"
  [ "$ONLY" = "  " ] || [[ "$ONLY" == *" $image "* ]] || continue
  echo "== $image:$TAG from $folder"
  gcloud builds submit "$ROOT/$folder" --project "$PROJECT" --region "$REGION" \
    --config "$HERE/cloudbuild.yaml" --service-account "$BUILD_SA" \
    --substitutions "_REGISTRY=$REGISTRY,_IMAGE=$image,_TAG=$TAG" --quiet
done
echo "built with tag $TAG in $REGISTRY"
