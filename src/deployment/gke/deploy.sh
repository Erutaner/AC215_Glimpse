#!/usr/bin/env bash
# Deploy the application to the cluster: apply the manifests with one image tag,
# wait until the new pods are ready, then run the smoke test on the public URL.
#
#   src/deployment/gke/deploy.sh            # the tag written in k8s/kustomization.yaml
#   src/deployment/gke/deploy.sh 1a2b3c4    # every Glimpse image at that tag
#
# kubectl must point at the cluster (cluster.sh credentials). Two things are created
# on the first deploy only and never overwritten afterwards:
#   ConfigMap search-index        which model + index the search service serves (set_index.sh)
#   Secret postgres-credentials   database user and a random password
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../../.." && pwd)"
. "$HERE/env.sh"
TAG="${1:-}"
DEFAULT_INDEX_URI="${DEFAULT_INDEX_URI:-https://storage.googleapis.com/glimpse-512102-data/indexes/ms4-siglip-b16-r64-312k}"
DEPLOYMENTS="postgres chromadb embed-service data-processor api-service search-service frontend"
k() { kubectl -n "$NAMESPACE" "$@"; }
settle() {  # DEPLOYMENT: wait until its replaced pods are gone, so a check cannot be answered by an old one
  for _ in $(seq 1 45); do
    [ "$(k get pods -l "app=$1" --no-headers | wc -l | tr -d ' ')" = "$(k get deployment "$1" -o jsonpath='{.status.replicas}')" ] && return 0
    sleep 2
  done
}

kubectl apply -f "$HERE/k8s/namespace.yaml"
k get configmap search-index >/dev/null 2>&1 ||
  k create configmap search-index --from-literal=INDEX_URI="$DEFAULT_INDEX_URI" \
    --from-literal=PREVIOUS_INDEX_URI="" --dry-run=client -o yaml | k apply -f -
if ! k get secret postgres-credentials >/dev/null 2>&1; then
  password="$(head -c 48 /dev/urandom | base64 | tr -dc 'A-Za-z0-9' | head -c 24)"
  k create secret generic postgres-credentials \
    --from-literal=POSTGRES_USER=glimpse --from-literal=POSTGRES_DB=glimpse \
    --from-literal=POSTGRES_PASSWORD="$password" \
    --from-literal=DATABASE_URL="postgresql://glimpse:$password@postgres:5432/glimpse"
fi
# The database schema, straight from db/init (read by Postgres when its data directory is empty).
k create configmap postgres-init --from-file="$ROOT/db/init" --dry-run=client -o yaml | k apply -f -

if [ -n "$TAG" ]; then
  kubectl kustomize "$HERE/k8s" | sed -E "s#($REGISTRY/[a-z-]+):[A-Za-z0-9._-]+#\1:$TAG#" | kubectl apply -f -
else
  kubectl apply -k "$HERE/k8s"
fi
# shellcheck disable=SC2086
k annotate deployment $DEPLOYMENTS --overwrite \
  kubernetes.io/change-cause="deploy.sh ${TAG:-(tag from kustomization.yaml)}" >/dev/null

# data-processor is ready when its first pass over the library is done (minutes on a new
# cluster, seconds afterwards). search-service: the old pod answers until the new one has
# loaded its index.
for d in $DEPLOYMENTS; do
  k rollout status "deployment/$d" --timeout=1800s
done
# Every replaced pod has to be gone before the checks, or a request can still land on one.
for d in $DEPLOYMENTS; do settle "$d"; done
k get deployments -o wide

# On the first deploy the load balancer needs a minute or two before the address answers.
BASE="http://$(k get service frontend -o jsonpath='{.spec.loadBalancerIP}')"
for _ in $(seq 1 30); do
  curl -fsS -m 5 -o /dev/null "$BASE/health" 2>/dev/null && break
  sleep 10
done
"$HERE/smoke.sh" "$BASE"
