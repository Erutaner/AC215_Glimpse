"""Everything a request handler needs, built once at startup."""

from __future__ import annotations

from dataclasses import dataclass

from ..clients import ConceptIndex, EmbedClient, VectorStore
from ..db import Database
from ..llm.base import LLM


@dataclass
class AppContext:
    db: Database
    embed: EmbedClient
    store: VectorStore
    concepts: ConceptIndex
    llm: LLM
