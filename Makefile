# Convenience targets. Plain `docker compose` commands work just as well; see README.
COMPOSE ?= docker compose
GPU_FILES = -f docker-compose.yml -f docker-compose.gpu.yml

.PHONY: up up-gpu down logs ps eval eval-gpu lock test clean finetune-image finetune-test finetune-push finetune-submit \
	search-test search-build search-index search-deploy search-smoke pipeline-test pipeline-smoke

## Build and start everything (pipeline + app). CPU only.
up:
	$(COMPOSE) up --build -d
	$(COMPOSE) logs -f data-collector data-processor

## Same, with the GPU handed to embed-service.
up-gpu:
	$(COMPOSE) $(GPU_FILES) up --build -d
	$(COMPOSE) logs -f data-collector data-processor

down:
	$(COMPOSE) down

## Stop and delete databases + derived data volumes (keeps ./data on disk).
clean:
	$(COMPOSE) down -v

logs:
	$(COMPOSE) logs -f --tail=200

ps:
	$(COMPOSE) ps

## Run the benchmark + evaluation container once.
eval:
	$(COMPOSE) --profile eval run --rm model-training

eval-gpu:
	$(COMPOSE) $(GPU_FILES) --profile eval run --rm model-training

## Regenerate uv lockfiles for every service (run after editing a pyproject).
lock:
	for d in src/model-deploy src/data-collector src/data-processor src/api-service src/mcp-service src/model-training src/model-finetune src/search-service src/ml-workflow; do \
	  (cd $$d && uv lock); done

## Lightweight unit tests; build the service images first (see README).
# Runtime images omit dev dependencies and tests. Install locked dev packages
# only in disposable containers; mount the checkout's tests read-only.
test:
	@for service in api-service data-processor mcp-service data-collector embed-service; do \
		source_dir=$$service; \
		if [ "$$service" = embed-service ]; then source_dir=model-deploy; fi; \
		docker run --rm --env GLIMPSE_RUN_MODEL_TESTS \
			--mount "type=bind,source=$(CURDIR)/src/$$source_dir/tests,target=/app/tests,readonly" \
			--entrypoint sh glimpse/$$service \
			-c 'uv sync --frozen --group dev --no-install-project && uv run --no-sync pytest -q -p no:cacheprovider' || exit $$?; \
	done

## ---- Fine-tuning job (src/model-finetune), see its README ----
FINETUNE_IMAGE ?= us-central1-docker.pkg.dev/glimpse-512102/glimpse/model-finetune:dev
WANDB_KEY_FILE ?= $(HOME)/secrets/wandb-key.txt
RUN ?= textcaps-lora
ARGS ?= --wandb --final-eval

## Build the training image. The context is src/ so glimpse-eval is copied in.
finetune-image:
	docker build -f src/model-finetune/Dockerfile -t $(FINETUNE_IMAGE) src

## Unit tests of the trainer inside its image (CPU, under a minute).
finetune-test:
	docker run --rm \
		--mount "type=bind,source=$(CURDIR)/src/model-finetune/tests,target=/app/tests,readonly" \
		--entrypoint sh $(FINETUNE_IMAGE) \
		-c 'uv sync --frozen --inexact --group dev --no-install-project && uv run --no-sync pytest -q -p no:cacheprovider'

finetune-push:
	docker push $(FINETUNE_IMAGE)

## Submit to Vertex AI (Spot T4): make finetune-submit RUN=my-run ARGS="--wandb --final-eval --epochs 5"
finetune-submit:
	cd src/model-finetune && python -m app.submit --image $(FINETUNE_IMAGE) --run-name $(RUN) \
		--wandb-key-file $(WANDB_KEY_FILE) -- --config configs/textcaps_lora.yaml $(ARGS)

## ---- Search service and pipeline (src/search-service, src/ml-workflow), see their READMEs ----
## Unit and API tests, no model download (needs uv).
search-test:
	cd src/search-service && uv run --group dev pytest -q

## Build the Cloud Run and indexer images on Cloud Build.
search-build:
	bash src/search-service/deploy/build.sh

## Index the ~30k photos on Vertex AI (LIMIT=200 INDEX_NAME=smoke for a quick run).
search-index:
	bash src/search-service/deploy/index_job.sh

## Deploy or redeploy the search API on Cloud Run, then call it.
search-deploy:
	bash src/search-service/deploy/deploy.sh

search-smoke:
	bash src/search-service/deploy/smoke.sh

pipeline-test:
	cd src/ml-workflow && uv run --group dev pytest -q

## Submit a small pipeline run to Vertex AI Pipelines.
pipeline-smoke:
	cd src/ml-workflow && uv run python pipeline.py run --smoke --no-wait
