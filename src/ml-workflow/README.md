# ml-workflow — pipeline orchestration (Milestone 3)

Empty on purpose in Milestone 2. The containerized steps that exist today
(`data-collector` → `data-processor` → `embed-service`) are the components that become
a Vertex AI Pipeline in MS3:

1. **collect** — pull new photos from the bucket (today: the collector's output).
2. **process** — the processor as a batch step with a data-version parameter.
3. **embed** — the embedding service as a Vertex AI endpoint (ViT-B/32, later the fine-tuned checkpoint).
4. **train** — CLIP fine-tuning job (Vertex AI custom training, W&B tracking), evaluated with `src/model-training`.
5. **promote** — swap the model behind `embed-service` only if Recall@5 improves.

The evaluation harness and the data versioning already in place are what make step 5 a
decision rather than a guess.
