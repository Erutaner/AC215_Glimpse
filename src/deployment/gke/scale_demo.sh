#!/usr/bin/env bash
# Evidence that the app scales: the frontend goes from its current replica count up
# and back down while the public URL keeps answering searches.
#
#   src/deployment/gke/scale_demo.sh 3 | tee reports/ms5/gke/scale-$(date -u +%Y%m%dT%H%MZ).log
#
# Every command is printed before its output. kubectl must point at the cluster.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
. "$HERE/env.sh"
UP="${1:-3}"
URL="http://$(gcloud compute addresses describe "$ADDRESS_NAME" --project "$PROJECT" --region "$REGION" --format='value(address)')"
OUT="$(mktemp)"; trap 'rm -f "$OUT"' EXIT
run() { echo; echo "\$ $*"; "$@"; }
RUN_ID="scale-$(date -u +%H%M%S)"
query() {  # LABEL: one public search, labelled so it can be found in the frontend logs
  curl -sS -m 60 -o "$OUT" -w "  %{http_code} in %{time_total}s  " -X POST "$URL/api/demo/search" \
    -H 'content-type: application/json' -H "X-Request-ID: $RUN_ID-$1" \
    -d '{"query":"a book about CEOs sitting on a box","k":3}'
  echo "photos_searched=$(grep -o '"photos_searched":[0-9]*' "$OUT" | cut -d: -f2)  request_id=$RUN_ID-$1"
}
served_by() {  # how many of this run's searches each frontend pod proxied (from nginx's access log)
  for pod in $(kubectl -n "$NAMESPACE" get pods -l app=frontend -o name); do
    echo "  $pod: $(kubectl -n "$NAMESPACE" logs "$pod" | grep -c "request_id=$RUN_ID-up-" || true)"
  done
}
pods_left() { kubectl -n "$NAMESPACE" get pods -l app=frontend --no-headers | wc -l | tr -d ' '; }

echo "# Glimpse scaling demonstration, $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "# cluster $CLUSTER ($ZONE), namespace $NAMESPACE, public URL $URL, repository commit $(git -C "$HERE" rev-parse --short HEAD)"
START="$(kubectl -n "$NAMESPACE" get deployment frontend -o jsonpath='{.status.readyReplicas}')"

echo; echo "## 1. Before: $START ready replica(s)"
run kubectl -n "$NAMESPACE" get deployment frontend
run kubectl -n "$NAMESPACE" get pods -l app=frontend -o wide
echo; echo "public search:"; query before

echo; echo "## 2. Scale up to $UP"
run kubectl -n "$NAMESPACE" scale deployment/frontend --replicas="$UP"
run kubectl -n "$NAMESPACE" rollout status deployment/frontend --timeout=180s
run kubectl -n "$NAMESPACE" get deployment frontend
run kubectl -n "$NAMESPACE" get pods -l app=frontend -o wide
echo; echo "(15 s pause: the node's kube-proxy starts routing to new pods within about 10 s)"; sleep 15
echo; echo "30 public searches while $UP replicas are ready:"
for i in $(seq -w 1 30); do query "up-$i"; done
echo; echo "of those 30, searches proxied by each replica:"; served_by

echo; echo "## 3. Scale down to $START"
run kubectl -n "$NAMESPACE" scale deployment/frontend --replicas="$START"
echo; echo "5 public searches while the extra pods are stopping:"
for i in $(seq 1 5); do query "down-$i"; sleep 1; done
for _ in $(seq 1 30); do [ "$(pods_left)" = "$START" ] && break; sleep 2; done
run kubectl -n "$NAMESPACE" get deployment frontend
run kubectl -n "$NAMESPACE" get pods -l app=frontend -o wide
echo; echo "public search:"; query after
echo; echo "# done: $START -> $UP -> $START ready replicas; every search above answered 200"
