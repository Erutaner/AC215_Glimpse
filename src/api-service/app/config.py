from __future__ import annotations

import os
from pathlib import Path

DATA_DIR = Path(os.environ.get("DATA_DIR", "/data"))
LIBRARY_DIR = DATA_DIR / "raw" / "library"
UPLOAD_DIR = LIBRARY_DIR / "uploads"
THUMB_DIR = DATA_DIR / "derived" / "thumbs"
DISPLAY_DIR = DATA_DIR / "derived" / "display"

DATABASE_URL = os.environ.get("DATABASE_URL", "postgresql://glimpse:glimpse@localhost:5432/glimpse")
CHROMA_HOST = os.environ.get("CHROMA_HOST", "localhost")
CHROMA_PORT = int(os.environ.get("CHROMA_PORT", "8001"))
CHROMA_COLLECTION = os.environ.get("CHROMA_COLLECTION", "photos")
EMBED_SERVICE_URL = os.environ.get("EMBED_SERVICE_URL", "http://localhost:8100").rstrip("/")

# LLM
LLM_PROVIDER = os.environ.get("LLM_PROVIDER", "gemini").lower()
GCP_PROJECT_ID = os.environ.get("GCP_PROJECT_ID", "")
GEMINI_LOCATION = os.environ.get("GEMINI_LOCATION", "global")
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.8-flash")              # chat / answers
GEMINI_FAST_MODEL = os.environ.get("GEMINI_FAST_MODEL", "gemini-2.5-flash")    # query planning
ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")
ANTHROPIC_MODEL = os.environ.get("ANTHROPIC_MODEL", "")
OPENAI_COMPAT_BASE_URL = os.environ.get("OPENAI_COMPAT_BASE_URL", "")
OPENAI_COMPAT_API_KEY = os.environ.get("OPENAI_COMPAT_API_KEY", "none")
OPENAI_COMPAT_MODEL = os.environ.get("OPENAI_COMPAT_MODEL", "")

# search
DEFAULT_K = 24
MAX_K = 200
OVERFETCH = 3                   # ask Chroma for k * OVERFETCH to survive post-filtering
CONCEPT_PROMPT_TEMPLATE = "a photo of {}"
# cosine thresholds for "is this photo about <concept>" (CLIP ViT-B/32, normalised)
CONCEPT_CONFIDENT = 0.27          # precision ~0.80 on the library ground truth
CONCEPT_UNCERTAIN = 0.25          # best F1 (0.61) for "is this photo about X"; see model-training/experiments

MAX_TOOL_ROUNDS = 4
CHAT_IMAGE_LIMIT = 4
