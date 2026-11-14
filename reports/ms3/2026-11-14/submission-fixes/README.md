# MS3 focused fixes and verification — 2026-11-14

Reviewed parent: `9ee705069b3d691779c78c6a2c1b5bd9d2f3a022` on `milestone3`.

## Deployment safety

The CLI previously accepted `run --smoke --deploy`. Smoke mode compares against
the pretrained baseline rather than production, so a successful smoke promotion
could deploy a weaker model. The CLI now rejects this combination before pipeline
compilation or submission, including when `--production-run-dir` is supplied.
The historical smoke did not deploy; this fixes a possible future operation.
The documented deployment example now uses a full candidate run.

## Executed tests

From each component directory, ran `python -m pytest -q`:

| Component | Result | Coverage relevant to this review |
|---|---|---|
| `src/ml-workflow` | 9 passed | Actual KFP compilation, task wiring, promotion decisions, and two new smoke/deploy rejection cases |
| `src/search-service` | 28 passed | API and index behavior using the suite's synthetic encoder/fixtures |

These 37 tests ran in an isolated Python 3.12 environment using dependencies
within the component's declared ranges, not an exact recreation of the committed
container/lock environment. Installed versions included KFP 2.18.0,
google-cloud-pipeline-components 2.23.0, google-cloud-aiplatform 1.165.1,
google-cloud-storage 3.17.1 and pytest 9.2.0. Three KFP JSON compilation warnings
and one Starlette/httpx deprecation warning were non-fatal. No model weights were
downloaded for these tests; they do not establish numerical model parity.

## Live deployed response

POST `https://glimpse-search-r4gwujqzea-uc.a.run.app/v1/search` with
`{"query":"a book about CEOs sitting on a box","k":3}` returned HTTP 200,
three ranked results, model `siglip-vit-b16`, index `ms3-siglip-b16-r64-30k`,
and `photos_searched: 30119`.

- [Raw POST response](../../../../docs/screenshots/ms3/search-api-live-20261114.json)
- [Browser GET response screenshot](../../../../docs/screenshots/ms3/search-api-live-20261114.png)

The browser GET used the same query and k and returned the same ranks. It is a
separate request, so its reported timing differs from the POST response.
The POST reported 425.64 ms server processing; the screenshot reports 178.95 ms.
Neither is end-to-end latency or a controlled performance benchmark.

## Remaining verification limits

- Cloud Logging for team project `glimpse-512102` denied the reviewing account
  permission. No authenticated request log or deployed revision/image digest was
  retrieved. A teammate with project log/revision access should add that evidence.
- The previous audit found matching training, index, and live checkpoint file
  hashes, but evaluation rebuilt a merged checkpoint with a different file hash.
  File serialization differences alone do not establish unequal tensors. Tensor
  equality between the evaluated merged state and the served `merged.pt` remains
  unverified; an owner with the cached artifacts should publish an equality record.
- These checks do not rerun training, fine-tuned evaluation, or the full cloud
  pipeline. No model was redeployed and no infrastructure was provisioned.

The root status now points to completed fine-tuning/selection and labels older
handoffs historical. The selected-model validation table no longer claims that
official validation was accessed only once across the project's history.
