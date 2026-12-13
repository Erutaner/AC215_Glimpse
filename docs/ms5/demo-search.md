# MS5 demo search acceptance check

Run from the repository root with Python 3.12. The client only uses the standard library. Give it a frontend origin, including the port if needed. It makes two POSTs to `/api/demo/search` without changing photos, votes or deployment state.

```bash
python tools/check_demo_search.py http://localhost:3000
```

Use a running Compose stack or a hosted frontend. The static preview replays a saved response and cannot verify the request ID or FastAPI validation. This check exercises the HTTP route. Keep Playwright for visuals and Ji's GKE smoke script for health, HTML and personal-library search.

## Wendy — PR checks and deployment

The existing `search-service` pytest job discovers `tests/test_frontend_http.py` on pushes and PRs. Keep its Linux runner, full repository checkout and working Docker daemon. No duplicate CI job is needed. The test uses the PR's nginx configuration and proxy include, Uvicorn, the actual FastAPI search handler and the existing six-photo FAISS fixture with a deterministic text encoder. The test changes only nginx's listen address for loopback, and resolves the upstream names locally. It needs neither a GCP account nor production traffic.

To repeat on a Linux Docker host with ports 8080 and 18080 available, from the repository root:

```bash
cd src/search-service
uv sync --frozen --group dev
GLIMPSE_HTTP_TEST=1 uv run --no-sync pytest -v -s tests/test_frontend_http.py
```

If running from Windows without a Linux Docker host, use the Actions job for the nginx test. The standalone client also runs in PowerShell against an existing frontend. For the post-merge job, wait for deployment readiness and run the client once against the deployed origin. Read the expected index from the approved release if checking a rollout. Keep the serving model independent of ordinary app image changes.

## Ji and Douglas — live release and rehearsal

Use the stable address from the GKE handoff when the cluster is running. The following pins are for the recorded December 11 bundle. Change them after intentional promotion or omit both for discovery.

```bash
python tools/check_demo_search.py http://34.29.170.208 --expect-index ms4-siglip-b16-r64-312k --expect-count 312479
```

Exit 0 prints `PASS demo search` with model, index, photo count, three ranked results, invalid-k status and a request ID. Save that line with the deployed SHA and UTC time. Exit 1 reports a connection, validation or contract failure. A timeout alone cannot establish cluster state. Check with the deployment owner before starting resources.

A valid query must return three distinct photos in rank order with non-increasing finite scores, usable IDs, sources, image URLs, and consistent tracing. A separate request with k=0 must return HTTP 422 identifying the k field. The client does not download images or judge relevance. Verify thumbnails and relevance in the browser before recording.
