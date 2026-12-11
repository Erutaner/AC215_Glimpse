#!/usr/bin/env bash
# Deploy the application to the cluster: apply the manifests with one image tag,
# wait until the new pods are ready, then run the smoke test on the public URL.
#
#   src/deployment/gke/deploy.sh            # the tag written in k8s/kustomization.yaml
#   src/deployment/gke/deploy.sh 1a2b3c4    # frontend and search-service at that tag
#
# kubectl must point at the cluster (cluster.sh credentials). The served index is
# not touched: it lives in the ConfigMap `search-index` (see set_index.sh).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
. "$HERE/env.sh"
TAG="${1:-}"
DEFAULT_INDEX_URI="${DEFAULT_INDEX_URI:-https://storage.googleapis.com/glimpse-512102-data/indexes/ms4-siglip-b16-r64-312k}"

settle() {  # DEPLOYMENT: wait until its replaced pods are gone, so a check cannot be answered by an old one
  for _ in $(seq 1 45); do
    [ "$(kubectl -n "$NAMESPACE" get pods -l "app=$1" --no-headers | wc -l | tr -d ' ')" =       "$(kubectl -n "$NAMESPACE" get deployment "$1" -o jsonpath='{.status.replicas}')" ] && return 0
    sleep 2
  done
}

kubectl apply -f "$HERE/k8s/namespace.yaml"
# First deploy only: which bundle to serve. Later deploys leave the value alone.
kubectl -n "$NAMESPACE" get configmap search-index >/dev/null 2>&1 ||
  kubectl -n "$NAMESPACE" create configmap search-index --from-literal=INDEX_URI="$DEFAULT_INDEX_URI"     --from-literal=PREVIOUS_INDEX_URI="" --dry-run=client -o yaml | kubectl apply -f -

if [ -n "$TAG" ]; then
  kubectl kustomize "$HERE/k8s" |
    sed -E "s#(/glimpse/(frontend|search-service)):[A-Za-z0-9._-]+#\1:$TAG#" |
    kubectl apply -f -
else
  kubectl apply -k "$HERE/k8s"
fi
kubectl -n "$NAMESPACE" annotate deployment frontend search-service --overwrite \
  kubernetes.io/change-cause="deploy.sh ${TAG:-(tag from kustomization.yaml)}"

# search-service: the old pod answers until the new one has downloaded and loaded its index.
kubectl -n "$NAMESPACE" rollout status deployment/search-service --timeout=900s
kubectl -n "$NAMESPACE" rollout status deployment/frontend --timeout=300s
settle search-service; settle frontend
kubectl -n "$NAMESPACE" get deployments -o wide

# On the first deploy the load balancer needs a minute or two before the address answers.
BASE="http://$(kubectl -n "$NAMESPACE" get service frontend -o jsonpath='{.spec.loadBalancerIP}')"
for _ in $(seq 1 30); do
  curl -fsS -m 5 -o /dev/null "$BASE/health" 2>/dev/null && break
  sleep 10
done
"$HERE/smoke.sh" "$BASE"
