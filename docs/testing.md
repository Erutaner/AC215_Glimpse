# Testing and continuous integration

Every push and pull request runs the same checks on GitHub Actions
([`.github/workflows/ci.yml`](../.github/workflows/ci.yml)): lint, the test
suite of every Python service with coverage, a coverage floor for the API and
backend, the frontend client tests and a browser system test, and a Docker
build of every service image. Results appear on each
commit and pull request; the per-service table is on the run's **Summary** page.

## What runs in CI

| Job | What it does | Fails when |
|---|---|---|
| **Lint** | `ruff` on all Python (`src`, `tests`, `tools`, `scripts`) for errors that break code at runtime: syntax errors, undefined names, invalid comparisons (rules `E9, F63, F7, F82`). `eslint` on the frontend JavaScript modules with bug-finding rules ([config](../.github/linters/eslint.config.mjs)). | any error; unused variables are reported as warnings |
| **Tests · &lt;service&gt;** | One job per service, in parallel. Installs the service's locked dependencies with `uv sync --frozen --group dev` (the same lock file its Docker image uses), then runs `pytest` with `pytest-cov`. Uploads `coverage.xml`, an HTML coverage report and JUnit results as artifacts. | any test fails |
| **Coverage report** | Reads every service's reports, writes a table of tests and coverage to the run summary, and adds up line coverage over the API and backend services ([script](../.github/scripts/coverage_report.py)). | API/backend coverage below **50%**, or a backend report is missing |
| **Frontend · client + browser tests** | `node --test` runs the frontend API client tests ([`tests/frontend-client.test.mjs`](../tests/frontend-client.test.mjs)). Then a Playwright system test ([`tests/e2e`](../tests/e2e/test_demo_search_ui.py)) starts the preview server, types a query into the real UI in Chromium and checks the results. Screenshots of every browser test are uploaded as the `frontend-e2e` artifact. | any client or browser check fails |
| **Build image · &lt;service&gt;** | `docker build` of each service image with Buildx and a GitHub Actions layer cache. Nothing is pushed; deployment is Milestone 5. | an image does not build |

**Coverage scope.** The 50% floor applies to the API and backend services:
`api-service`, `search-service`, `data-processor`, `mcp-service`,
`data-collector` and `model-deploy`. Lines are summed over all six, so the
number is the share of all backend statements that tests execute. The data
science packages (`glimpse-eval`, `model-finetune`, `ml-workflow`) are tested
and reported in the same table but do not count toward the floor.

**Where it stands.** Before MS4 the backend total was 42.3%, with `api-service`
at 33.4% (its routers had no tests). The API integration tests and client unit
tests raised `api-service` to 65.3% and the backend total to 54.3% (CI run of
Nov 29, 2026; the latest numbers are always on the run summary):

| Service | Tests | Line coverage |
|---|---:|---:|
| api-service | 45 | 65.3% |
| search-service | 28 | 68.9% |
| mcp-service | 2 | 73.4% |
| data-collector | 5 | 42.7% |
| data-processor | 7 | 40.7% |
| model-deploy | 3 (1 skipped: needs real CLIP weights) | 22.3% |
| **API/backend total** | **90** | **54.3%** |
| glimpse-eval (data science) | 21 | 83.3% |
| model-finetune (data science) | 55 | 57.3% |
| ml-workflow (data science) | 9 | 71.6% |

## Test types

| Type | What it checks | Where |
|---|---|---|
| **Unit** | One function or class at a time, with fakes for anything outside the process. | `src/api-service/tests/test_units.py`, `test_clients_db.py`; `src/glimpse-eval/tests/test_metrics.py`, `test_stats.py`; `src/search-service/tests/test_index.py`; `src/model-finetune/tests`; `src/data-processor/tests`; `src/data-collector/tests`; `src/model-deploy/tests` |
| **Integration** | Several real components together through their public interface. | `src/api-service/tests/test_api_routes.py` (every HTTP route through FastAPI's test client, with the real routers, serializers and library service over an in-memory database); `src/search-service/tests/test_api.py` (the search API over a real faiss HNSW index); `src/glimpse-eval/tests/test_end_to_end.py` (prepare → evaluate → compare on a small image set); `src/ml-workflow/tests` (the Vertex pipeline compiles and the promotion gate decides correctly) |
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

## Run the tests yourself

Prerequisites: [uv](https://docs.astral.sh/uv/) and Python 3.12. Docker is only
needed for the image builds.

One service, with coverage (replace the service and package as needed):

```bash
cd src/api-service
uv sync --frozen --group dev
uv pip install pytest-cov
uv run --no-sync pytest --cov=app --cov-report=term-missing
```

| Service | `--cov=` package |
|---|---|
| api-service, data-processor, mcp-service, data-collector, model-deploy, model-finetune | `app` |
| search-service | `search_service` |
| glimpse-eval (no lock file: use `uv sync --group dev`) | `glimpse_eval` |
| ml-workflow | `pipeline` |

All services in one go, from the repository root:

```bash
for s in api-service search-service data-processor mcp-service data-collector model-deploy glimpse-eval model-finetune ml-workflow; do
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
  per service, and the API/backend total against the 50% floor.
- **Line by line:** download the `coverage-<service>` artifact from the run and
  open `htmlcov/index.html`.
