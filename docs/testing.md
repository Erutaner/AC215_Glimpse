# Testing, continuous integration and deployment

Every push and pull request runs the same checks on GitHub Actions
([`.github/workflows/ci.yml`](../.github/workflows/ci.yml)): lint, the test
suite of every Python service with coverage, a 70% coverage floor for the API
and backend, the frontend client tests, and a Docker build of every service
image. Pull requests and `main` also run the browser system test. An application change on
`main` that passes every check is deployed to the GKE cluster and checked on
the public URL. Results appear on each commit and pull request; the
per-service table is on the run's **Summary** page.

```
push / pull request ──► lint ─┐
                        tests (10 packages, coverage) ──► coverage floor 70% ─┐
                        frontend client (+ browser test on PRs and main) ────┤
                        docker build (7 images) ─────────────────────────────┤
                                                                             ▼
                         push to main only:  deploy ── start cluster if stopped
                                                     ── record served index
                                                     ── Cloud Build, tag = commit SHA
                                                     ── kubectl apply + rollout status
                                                     ── smoke test the public URL
                                                     ── same index still served
```

## What runs in CI

| Job | What it does | Fails when |
|---|---|---|
| **Lint** | `ruff` on all Python (`src`, `tests`, `tools`, `scripts`) for errors that break code at runtime: syntax errors, undefined names, invalid comparisons (rules `E9, F63, F7, F82`). `eslint` on the frontend JavaScript modules with bug-finding rules ([config](../.github/linters/eslint.config.mjs)). | any error; unused variables are reported as warnings |
| **Tests · &lt;service&gt;** | One job per service, in parallel. Installs the service's locked dependencies with `uv sync --frozen --group dev` (the same lock file its Docker image uses), then runs `pytest` with `pytest-cov`. Uploads `coverage.xml`, an HTML coverage report and JUnit results as artifacts. | any test fails |
| **Coverage report** | Reads every service's reports, writes a table of tests and coverage to the run summary, and adds up line coverage over the API and backend services ([script](../.github/scripts/coverage_report.py)). | API/backend coverage below **70%**, or a backend report is missing |
| **Frontend · client + browser tests** | `node --test` runs the frontend API client tests ([`tests/frontend-client.test.mjs`](../tests/frontend-client.test.mjs)) on every push. On pull requests and `main`, a Playwright system test ([`tests/e2e`](../tests/e2e/test_demo_search_ui.py)) also starts the preview server, types a query into the real UI in Chromium and checks the results. Screenshots of every browser test are uploaded as the `frontend-e2e` artifact. | any client or browser check fails |
| **Build image · &lt;service&gt;** | `docker build` of each service image with Buildx and a GitHub Actions layer cache, so a broken Dockerfile fails the pull request. Nothing is pushed here. | an image does not build |
| **Deploy to GKE** (push to `main` only) | Runs only after every job above passed, when a push includes an application change. The *Release needed?* job skips app rollout for changes confined to Markdown, `docs/`, `reports/`, `src/ml-workflow/` or `.github/workflows/`. A manual CI run on `main` requests a release. Signs in with the `GCP_SA_KEY` secret, points `kubectl` at the cluster, starts it if it was scaled to 0 nodes, and records which search index the public URL serves. Then builds every image on Cloud Build tagged with the short commit SHA ([`build.sh`](../src/deployment/gke/build.sh)), applies the manifests with that tag and waits for every rollout ([`deploy.sh`](../src/deployment/gke/deploy.sh)), and runs the smoke test plus [`tools/check_demo_search.py`](../tools/check_demo_search.py) against the public URL with `--expect-index` set to the index recorded before. The run summary lists the tag, the URL and the deployments. If the job had to start the cluster, its last step stops it again (also after a failure), so a release does not leave nodes running; a cluster that was already on is left on. | a build, rollout or smoke check fails, or the served index changed |

**A release never changes the model or index.** `deploy.sh` creates the
`search-index` ConfigMap only on the first deploy and never overwrites it.
The [Vertex pipeline](../src/ml-workflow/README.md) can promote a new bundle after
the quality checks pass. Operators can also use [`set_index.sh`](../src/deployment/gke/set_index.sh)
to switch bundles or roll back. The deploy job checks this: the index name the public URL reports must be
the same before and after the rollout.

**Integration test on every pull request.** Besides the in-process API tests,
the search-service job runs a live HTTP test (added in PR #5): it serves the
real FastAPI search service over a six-photo FAISS fixture, routes requests the
way the frontend's nginx configuration does, and runs
`tools/check_demo_search.py` against it. That checks three ranked results,
`X-Request-ID` propagation and a 422 for an invalid `k`, the same check the
deploy job runs on the hosted URL.

**Coverage scope.** The 70% floor applies to the API and backend services:
`api-service`, `search-service`, `data-processor`, `mcp-service`,
`data-collector` and `model-deploy`. Lines are summed over all six, so the
number is the share of all backend statements that tests execute. The data
science packages (`glimpse-eval`, `model-finetune`, `model-training`, `ml-workflow`) are tested
and reported in the same table but do not count toward the floor.

**Where it stands.** API/backend coverage is **78.8%** (3442 of 4368
statements), up from 58.5% at the end of MS4 and 42.3% before it. The MS5 gain
comes from new tests for the two batch containers, which had their clients,
pipeline and entry points at 0%:

- `data-processor` ([`tests/test_pipeline_and_clients.py`](../src/data-processor/tests/test_pipeline_and_clients.py)):
  Postgres helpers with retries and transactions, the embedding-service client
  (`httpx.MockTransport`), the ChromaDB vector store, reverse geocoding, the
  per-file `prepare` step on real JPEGs with and without EXIF/GPS, batch
  ingest with exact copies, aliases and failures, vector repair, regrouping
  into duplicate groups and trip collections, and the main loop including
  error recovery and reconnect. 41% → 94.5%.
- `data-collector` ([`tests/test_pipeline_io.py`](../src/data-collector/tests/test_pipeline_io.py)):
  the Unsplash TSV and keyword loader, dataset download and extraction, the
  Cloud Storage upload (fake `google.cloud.storage`), image download with
  retries, every screenshot layout, home photos and the scheduling fallback,
  the prebuilt-library download, and a full `main()` run that builds a small
  library and checks the manifest, files, EXIF and done marker. 43% → 98.7%.

The denominator did not change: tests are not counted, only the services' own
code. The table records [the December 14 application release](https://github.com/Erutaner/AC215_Glimpse/actions/runs/49332205238/job/151805019600). See the latest run summary for subsequent test additions.

| Service | Tests | Line coverage |
|---|---:|---:|
| api-service | 45 | 65.3% (973/1491) |
| search-service | 60 | 81.0% (823/1016) |
| data-processor | 28 | 94.5% (770/815) |
| data-collector | 31 | 98.7% (788/798) |
| mcp-service | 2 | 73.4% (47/64) |
| model-deploy | 3 (1 skipped: needs real CLIP weights) | 22.3% (41/184) |
| **API/backend total** | **169** | **78.8% (3442/4368)** |
| glimpse-eval (data science) | 21 | 83.3% |
| model-finetune (data science) | 55 | 57.3% |
| ml-workflow (data science) | 35 | 82.8% |
| model-training (legacy evaluation) | 2 | 6.1% |

### Coverage gaps

The table highlights modules with limited coverage in the recorded run. For exact
line numbers, open the service's `coverage-*` artifact and inspect `htmlcov/index.html`.
The following examples receive no direct coverage in the backend test suites.

- [`configure_credentials`](../src/api-service/app/gcp.py) depends on deployment credentials.
- [Gemini `structured` and `chat`](../src/api-service/app/llm/gemini.py) call a live provider.
- [`lifespan`, `embed_text` and `embed_image`](../src/model-deploy/app/main.py) depend on loading the encoder. The deployed personal-library check exercises embedding separately from unit coverage.


| Module | Coverage | Why it is not unit tested |
|---|---:|---|
| `api-service/app/llm/anthropic_.py`, `gemini.py`, `openai_compat.py` | 0% | Thin adapters over paid LLM APIs; they need API keys and network. The provider-neutral base class is 96% covered; the hosted demo exercised Gemini. |
| `api-service/app/services/query.py`, `search.py`, `tools.py`, `stats.py`, `planner.py`, `chat.py` | 13–41% | The smart-search and assistant paths call the embedding service, ChromaDB and an LLM together. The plain library and search routes they build on are covered by `test_api_routes.py`. Next step: run them against the fakes already used in `test_clients_db.py`. |
| `api-service/app/gcp.py` | 0% | Reads Google Cloud credentials at start-up; only meaningful on GCP. |
| `model-deploy/app/main.py`, `encoder.py` | 0%, 42% | Loading CLIP/SigLIP weights (hundreds of MB) is too slow for CI. The one test that needs them is skipped there; the service is exercised end to end by the deploy smoke test. |
| `search-service/search_service/model.py`, `storage.py`, `build_index.py` (offline parts) | 34–62% | Model loading and Cloud Storage downloads. The index, API and scale code around them are 89–99% covered with a fake text encoder and a local index. |

`src/model-training` is the MS2 evaluation harness that `glimpse-eval`
replaced. It is not deployed, but its container is still in the repository, so
its tests (`tests/test_metrics.py`) run in the matrix as a data science package,
outside the coverage floor.

## Test types

| Type | What it checks | Where |
|---|---|---|
| **Unit** | One function or class at a time, with fakes for anything outside the process. | `src/api-service/tests/test_units.py`, `test_clients_db.py`; `src/glimpse-eval/tests/test_metrics.py`, `test_stats.py`; `src/search-service/tests/test_index.py`; `src/model-finetune/tests`; `src/data-processor/tests`; `src/data-collector/tests`; `src/model-deploy/tests` |
| **Integration** | Several real components together through their public interface. | `src/api-service/tests/test_api_routes.py` (every HTTP route through FastAPI's test client, with the real routers, serializers and library service over an in-memory database); `src/search-service/tests/test_api.py` (the search API over a real faiss HNSW index); `src/glimpse-eval/tests/test_end_to_end.py` (prepare → evaluate → compare on a small image set); `src/ml-workflow/tests` (the Vertex pipeline compiles and the promotion gate decides correctly); `src/data-collector/tests/test_pipeline_io.py` (a full collector run on a tiny dataset: planner, image writing with EXIF, variants, copies, screenshots, manifest); `src/data-processor/tests/test_pipeline_and_clients.py` (ingest and regroup over fake Postgres, Chroma and embedding service); the search-service live HTTP check from PR #5 |
| **System** | A user flow through the running application in a browser. | `tests/e2e/test_demo_search_ui.py`: Playwright opens the real UI in Chromium, chooses the indexed demo collection, types a description and presses Enter. It checks that the browser sent `POST /api/demo/search` with `k=10`, that the three expected photos appear in rank order with their scores and captions, and that the collection size is shown. It also checks the error state (service returns 503), the empty state, and that personal-library search still uses `/api/v1/search`. The server is [`tools/preview_frontend.py`](../tools/preview_frontend.py), which answers with the committed MS3 service response, so the result is deterministic. |

No test needs a GPU, a cloud account, a database server or a model download.
External services are replaced in-process: `httpx.MockTransport` for the
embedding service, small fake classes for Chroma and the Postgres pool, and a
deterministic fake text encoder for the search service.

## Tools

- **pytest** runs the tests; **pytest-cov** (coverage.py) measures line coverage.
- **FastAPI `TestClient`** (httpx) drives the HTTP APIs in-process.
- **Playwright** (Chromium) drives the web UI; **`node --test`** runs the frontend client tests.
- **ruff** and **ESLint** lint Python and JavaScript.
- **uv** installs each service's locked dependencies, the same way its Dockerfile does.
- **GitHub Actions** runs everything on each push and pull request; **Docker Buildx** builds the images.
- **Cloud Build**, **Artifact Registry** and **kubectl** (via `google-github-actions/auth` and `setup-gcloud`) release `main` to GKE.
- **pre-commit** runs the lint rules and the tests of the services you changed before each commit.

## Run the tests yourself

Prerequisites: [uv](https://docs.astral.sh/uv/) and Python 3.12. Docker is only
needed for the image builds.

Before each commit (set up once):

```bash
uv tool install pre-commit
pre-commit install          # then every git commit runs the hooks
pre-commit run --all-files  # or run them by hand
```

The hooks ([`.pre-commit-config.yaml`](../.pre-commit-config.yaml)) run ruff
with the CI rules, ESLint on changed frontend files, YAML and merge-conflict
checks, and the pytest suite of each backend service whose files you changed.

One service, with coverage (replace the service and package as needed):

```bash
cd src/api-service
uv sync --frozen --group dev
uv pip install pytest-cov
uv run --no-sync pytest --cov=app --cov-report=term-missing
```

| Service | `--cov=` package |
|---|---|
| api-service, data-processor, mcp-service, data-collector, model-deploy, model-finetune, model-training | `app` |
| search-service | `search_service` |
| glimpse-eval (no lock file: use `uv sync --group dev`) | `glimpse_eval` |
| ml-workflow | `pipeline` |

All services in one go, from the repository root:

```bash
for s in api-service search-service data-processor mcp-service data-collector model-deploy glimpse-eval model-finetune model-training ml-workflow; do
  (cd src/$s && { [ -f uv.lock ] && uv sync --frozen --group dev || uv sync --group dev; } \
    && uv pip install -q pytest-cov && uv run --no-sync pytest -q) || exit 1
done
```

Frontend (Node 20+ for the client tests; the browser test needs no running stack):

```bash
node --test tests/frontend-client.test.mjs
uvx --from playwright==1.49.1 playwright install chromium
uv run --no-project --with pytest==8.3.4 --with playwright==1.49.1 pytest tests/e2e
```

Screenshots of each browser test are written to `tmp/e2e/`.

Lint:

```bash
uvx ruff@0.8.6 check --select E9,F63,F7,F82 src tests tools scripts
npx --yes eslint@9.17.0 --config .github/linters/eslint.config.mjs src/frontend-app/public/js
```

Build one image, as CI does:

```bash
docker build -t glimpse/api-service:local src/api-service
```

The older container-based runner still works: `make test` runs the unit tests
inside the built service images (see the main README).

## Reading the results

- **On GitHub:** open the commit or pull request, then **Checks → CI**. The
  run's **Summary** page shows the table of tests, failures, skips and coverage
  per service, and the API/backend total against the 70% floor. On `main`, the
  **Deploy to GKE** job's summary shows the image tag, the public URL, the
  index served before and after, and the deployments.
- **Line by line:** download the `coverage-<service>` artifact from the run and
  open `htmlcov/index.html`.
