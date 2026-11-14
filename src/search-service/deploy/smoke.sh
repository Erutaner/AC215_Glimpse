#!/usr/bin/env bash
# Call the deployed service the way the README shows (also the MS3 "curl" evidence).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/env.sh"
URL="${URL:-$(gcloud run services describe "$SERVICE" --project "$PROJECT" --region "$REGION" --format 'value(status.url)')}"

echo "== GET $URL/health"
curl -sS --max-time 120 "$URL/health"; echo
echo "== POST $URL/v1/search"
curl -sS --max-time 60 -X POST "$URL/v1/search" -H "Content-Type: application/json" \
  -d '{"query": "a book about CEOs sitting on a box", "k": 3}' | python3 -m json.tool
