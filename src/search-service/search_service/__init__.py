"""Glimpse search service: the fine-tuned retrieval model behind an HTTP API.

Two entry points share this package:

* `python -m search_service.build_index` embeds a photo collection with the
  fine-tuned model, builds an HNSW index and writes an index bundle to GCS.
  It runs as a Vertex AI custom job (GPU) or locally (CPU, small sets).
* `uvicorn search_service.api:app` loads a bundle and answers text queries.
  It runs on Cloud Run.

A bundle holds the index and the text encoder that matches it, so the
service can never encode queries with a different model than the one that
embedded the photos.
"""

__version__ = "0.1.0"
