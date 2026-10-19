# Convenience targets. Plain `docker compose` commands work just as well; see README.
COMPOSE ?= docker compose
GPU_FILES = -f docker-compose.yml -f docker-compose.gpu.yml

.PHONY: up up-gpu down logs ps eval eval-gpu lock test clean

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
	for d in src/model-deploy src/data-collector src/data-processor src/api-service src/mcp-service src/model-training; do \
	  (cd $$d && uv lock); done

## Unit tests for the Python services (run inside their images).
test:
	$(COMPOSE) run --rm --no-deps api-service pytest -q
	$(COMPOSE) run --rm --no-deps data-processor pytest -q
	$(COMPOSE) run --rm --no-deps mcp-service pytest -q
