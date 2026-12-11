#!/usr/bin/env bash
# Smoke test of the hosted app through its public URL: the UI is served, both search
# paths return results, and an invalid request is rejected.
#
#   src/deployment/gke/smoke.sh                        # this deployment's reserved address
#   src/deployment/gke/smoke.sh http://localhost:3000  # any base URL
#   SMOKE_LIBRARY=0 src/deployment/gke/smoke.sh        # skip the personal-library checks
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
. "$HERE/env.sh"
BASE="${1:-http://$(gcloud compute addresses describe "$ADDRESS_NAME" --project "$PROJECT" --region "$REGION" --format='value(address)')}"
QUERY="${QUERY:-a book about CEOs sitting on a box}"
body="$(mktemp)"; trap 'rm -f "$body"' EXIT
fail() { echo "FAIL: $*" >&2; exit 1; }
field() { grep -o "\"$1\":[^,}]*" "$body" | head -1 | cut -d: -f2- | tr -d '"'; }
post() {  # PATH JSON -> http status, body in $body
  curl -sS -m 90 -o "$body" -w '%{http_code}' -X POST "$BASE$1" -H 'content-type: application/json' -d "$2"
}

code="$(curl -sS -m 10 -o "$body" -w '%{http_code}' "$BASE/health")"
[ "$code" = 200 ] || fail "GET /health -> $code"
code="$(curl -sS -m 10 -o "$body" -w '%{http_code}' "$BASE/")"
[ "$code" = 200 ] && grep -qi "<title" "$body" || fail "GET / -> $code (no page)"

# Indexed demo collection: frontend -> search service (fine-tuned SigLIP + HNSW)
code="$(post /api/demo/search "{\"query\":\"$QUERY\",\"k\":3}")"
[ "$code" = 200 ] || fail "POST /api/demo/search -> $code: $(head -c 300 "$body")"
results="$(grep -o '"rank":' "$body" | wc -l | tr -d ' ')"
photos="$(field photos_searched)"; index="$(field index)"
[ "$results" = 3 ] || fail "demo search: expected 3 results, got $results"
[ -n "$photos" ] || fail "demo search: no photos_searched in the response"
code="$(post /api/demo/search '{"query":"x","k":0}')"
[ "$code" = 422 ] || fail "demo search: k=0 should be rejected with 422, got $code"
echo "OK demo collection   $BASE  index=$index  photos_searched=$photos  results=$results  invalid k -> 422"

# Personal library: frontend -> api-service -> embed-service, ChromaDB, Postgres
if [ "${SMOKE_LIBRARY:-1}" = 1 ]; then
  code="$(curl -sS -m 30 -o "$body" -w '%{http_code}' "$BASE/api/v1/library")"
  [ "$code" = 200 ] || fail "GET /api/v1/library -> $code: $(head -c 300 "$body")"
  library="$(head -c 160 "$body")"
  code="$(post /api/v1/search '{"query":"sunset over the ocean","k":3,"smart":false}')"
  [ "$code" = 200 ] || fail "POST /api/v1/search -> $code: $(head -c 300 "$body")"
  hits="$(grep -o '"score":' "$body" | wc -l | tr -d ' ')"
  [ "$hits" -ge 1 ] || fail "library search returned no hits"
  echo "OK personal library  $BASE  search hits=$hits  library: $library"
fi
