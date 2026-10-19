# model-deploy — CLIP embedding service

The one container that needs a GPU, and the unit of scaling later: an HTTP
service that turns images and text into the same 512-dimensional space using
open_clip (`ViT-B-32` / OpenAI weights by default). Every other component talks
to it over HTTP, so the model can be swapped or scaled without touching them.

## Endpoints

| Method | Path           | Body                                                                   | Returns |
| ------ | -------------- | ---------------------------------------------------------------------- | ------- |
| GET    | `/health`      |                                                                        | model, device, dim |
| POST   | `/embed/text`  | `{"texts": ["a foggy hike"]}`                                          | unit vectors |
| POST   | `/embed/image` | multipart `files=@a.jpg` **or** `{"paths": ["raw/library/x.jpg"]}`     | unit vectors + LAION aesthetic score |

Paths are relative to the shared data volume (`/data`), which lets the
processor embed thousands of files without streaming bytes over HTTP.

## Run

```bash
docker compose up embed-service                    # CPU
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up embed-service   # GPU
curl -s localhost:8100/health
curl -s localhost:8100/embed/text -H 'content-type: application/json' -d '{"texts":["a dog on a beach"]}' | head -c 200
```

## Configuration

| Variable          | Default    | Meaning |
| ----------------- | ---------- | ------- |
| `CLIP_MODEL`      | `ViT-B-32-quickgelu` | open_clip model name (`ViT-L-14`, `ViT-B-16-SigLIP`, …) |
| `CLIP_PRETRAINED` | `openai`   | pretrained tag |
| `EMBED_DEVICE`    | `auto`     | `cuda`, `cpu`, or `auto` |
| `DATA_DIR`        | `/data`    | root for JSON `paths` requests |

Weights are downloaded at image build time, so the container starts without
network access. The aesthetic head (`sa_0_4_vit_b_32_linear.pth`, LAION) is a
single linear layer on the normalised image embedding and is only applied for
`ViT-B-32`.

## Tests

```bash
uv run pytest -q                          # fast tests
GLIMPSE_RUN_MODEL_TESTS=1 uv run pytest    # also loads the real model
```
