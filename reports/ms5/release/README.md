# MS5: automatic release from `main` — record

A push to `main` runs the checks and then the **Deploy to GKE** job
(`.github/workflows/ci.yml`; described in `docs/testing.md`). This file records the
first releases, on 2026-12-13 (UTC).

## The passing release

| | |
|---|---|
| Run | [49157676155](https://github.com/Erutaner/AC215_Glimpse/actions/runs/49157676155) |
| Trigger | merge of PR #8 into `main`, commit `9d275a8` |
| Checks before the release | lint, tests of 10 packages, coverage floor, frontend and browser tests, 7 image builds: all passed |
| *Release needed?* | yes (the push changed code, not only documentation) |
| Images | all six built on Cloud Build with tag `9d275a8` |
| Rollout | `postgres`, `chromadb`, `embed-service`, `data-processor`, `api-service`, `search-service`, `frontend`: all rolled out |
| Served index | `ms4-siglip-b16-r64-312k` before and after (a release does not change it) |
| Cluster | was stopped; the job started it and stopped it again at the end |

What the job did and how long each step took (29 minutes in total):

| Step | Duration | Result |
|---|---|---|
| Sign in, install gcloud and kubectl, point kubectl at the cluster | 1 min | |
| Start the cluster (it had 0 nodes) and wait until both searches answer | 4.5 min | `up: http://34.29.170.208` |
| Record the served index | 1 s | `PASS demo search: model=siglip-vit-b16 index=ms4-siglip-b16-r64-312k photos=312479 ranked=3 invalid_k=422` |
| Build six images on Cloud Build | 17.5 min | `built with tag 9d275a8` |
| Apply the manifests, wait for every rollout, smoke test | 2.9 min | see below |
| Check the public URL again, same index expected | 1 s | `PASS demo search: ... index=ms4-siglip-b16-r64-312k photos=312479 ranked=3 invalid_k=422` |
| Stop the cluster (this release had started it) | 3.1 min | `stopped: 0 nodes.` |

The smoke test at the end of the rollout, through the public URL:

```
OK demo collection   http://34.29.170.208  index=ms4-siglip-b16-r64-312k  photos_searched=312479  results=3  invalid k -> 422
OK personal library  http://34.29.170.208  search hits=3  library: {"total_photos":937,"total_files":961,"screenshots":14, ...}
```

## The release before it failed its check, and why

| | |
|---|---|
| Run | [49151940863](https://github.com/Erutaner/AC215_Glimpse/actions/runs/49151940863) |
| Trigger | merge of PR #6 into `main`, commit `13b73a2` |
| Result | every deployment rolled out at `13b73a2`, the index was kept and the cluster was stopped at the end, but the smoke test failed: `POST /api/v1/search -> 500` |

Cause, from the pod events and the API log: the old `embed-service` pod was stopped at
19:44:43 while the Service still sent it requests for a few seconds; the check ran at
19:44:48 and the API got `httpx.ConnectError: Connection refused` from the embed service.
A visitor searching the personal library in those seconds would have seen the same error.

Fix (PR #8): `embed-service` waits 10 s before it stops, as the frontend, the API and the
search service already did, and `deploy.sh` waits until the replaced pods of every
deployment are gone before it runs the checks. The next release, above, passed.

The failed run also showed that the last step works when something goes wrong: the cluster
was stopped although the job had failed.

## What does not start a release

A push that only changes documentation (Markdown files, `docs/`, `reports/`) is not released:
the *Release needed?* job reports "Only documentation changed: nothing to release" and the
deploy job is skipped. The commit that added this file is such a push; its run on `main`
shows the skipped deploy job. A run started by hand from the Actions tab always releases.

## Cost of one release

About 30 minutes of one e2-standard-4 node and six Cloud Build builds: roughly $0.70.
Most of the time is the image builds, which start from an empty cache every time.
