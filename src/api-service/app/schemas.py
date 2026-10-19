"""Pydantic models for the public API. GPS coordinates are deliberately absent."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


class Photo(BaseModel):
    id: str
    filename: str
    taken_at: datetime | None
    taken_at_source: str | None
    year: int | None
    month: int | None
    place: str | None
    city: str | None
    country: str | None
    camera: str | None
    lens: str | None
    iso: int | None
    f_number: float | None
    exposure: str | None
    focal_length: float | None
    width: int | None
    height: int | None
    is_screenshot: bool
    quality: float | None
    aesthetic: float | None
    sharpness: float | None
    tags: list[str]
    tag_scores: list[float]
    dup_group_id: str | None
    event_id: str | None
    favorite: bool
    deleted: bool
    attribution: str | None
    thumb_url: str
    display_url: str


class PhotoPage(BaseModel):
    items: list[Photo]
    total: int
    page: int
    page_size: int


class Filters(BaseModel):
    year: int | None = None
    month: int | None = None
    country: str | None = None
    city: str | None = None
    place: str | None = None
    camera: str | None = None
    date_from: str | None = None
    date_to: str | None = None
    collection_id: str | None = None
    event_id: str | None = None
    favorites_only: bool = False
    include_screenshots: bool = False
    screenshots_only: bool = False
    tag: str | None = None


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=500)
    k: int = Field(24, ge=1, le=200)
    filters: Filters = Field(default_factory=Filters)
    smart: bool = True            # let the planner turn "snow in Vermont last winter" into prompts + filters


class SearchHit(BaseModel):
    photo: Photo
    score: float
    matched_tags: list[str]


class QueryPlan(BaseModel):
    intent: Literal["search", "count", "list", "stats", "chat"] = "search"
    prompts: list[str] = []
    concept: str | None = None
    filters: Filters = Field(default_factory=Filters)
    group_by: str | None = None
    rationale: str | None = None
    used_llm: bool = False


class SearchResponse(BaseModel):
    query: str
    plan: QueryPlan | None
    results: list[SearchHit]
    total_candidates: int
    took_ms: float
    model: str


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=500)
    k: int = Field(24, ge=1, le=200)


class QueryResponse(BaseModel):
    question: str
    plan: QueryPlan
    answer: str
    count: int | None = None
    confident: int | None = None
    uncertain: int | None = None
    stats: list[dict[str, Any]] | None = None
    photos: list[SearchHit] = []
    took_ms: float


class StatRow(BaseModel):
    key: str
    label: str
    count: int


class StatsResponse(BaseModel):
    by: str
    rows: list[StatRow]
    total: int


class Collection(BaseModel):
    id: str
    name: str
    kind: str
    description: str | None
    cover: Photo | None
    photo_count: int
    start_at: datetime | None
    end_at: datetime | None
    place: str | None


class CollectionCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=120)
    description: str | None = None
    photo_ids: list[str] = []


class CollectionUpdate(BaseModel):
    name: str | None = None
    description: str | None = None
    cover_photo_id: str | None = None


class PhotoIds(BaseModel):
    photo_ids: list[str]


class DupGroup(BaseModel):
    id: str
    best_photo_id: str | None
    size: int
    method: str | None
    resolved: bool
    photos: list[Photo]


class ResolveRequest(BaseModel):
    keep: list[str] = []
    delete: list[str] = []


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000)
    session_id: str | None = None


class ToolCall(BaseModel):
    name: str
    args: dict[str, Any]
    result_summary: str


class ChatResponse(BaseModel):
    session_id: str
    answer: str
    photos: list[Photo]
    tool_calls: list[ToolCall]
    model: str
    took_ms: float


class LibrarySummary(BaseModel):
    total_photos: int
    total_files: int
    screenshots: int
    deleted: int
    favorites: int
    first_photo: datetime | None
    last_photo: datetime | None
    years: list[StatRow]
    countries: list[StatRow]
    cameras: list[StatRow]
    collections: int
    auto_collections: int
    dup_groups: int
    dup_groups_unresolved: int
    pending_ingest: int
    embed_model: str | None
    llm: str
    last_ingest: dict[str, Any] | None
