"""The two things Glimpse needs from a language model:

1. `structured(...)`  - one prompt in, a JSON object matching a schema out
                        (query planning).
2. `chat(...)`        - a tool-using conversation: the model may call library
                        tools; tool results can carry images so the final
                        answer is grounded in what the photos actually show.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Protocol


@dataclass
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]          # JSON schema (object)


@dataclass
class ToolImage:
    data: bytes
    mime_type: str
    caption: str


@dataclass
class ToolResult:
    data: dict[str, Any]                # JSON-serialisable
    images: list[ToolImage] = field(default_factory=list)
    summary: str = ""                   # one line for the UI trace


ToolExecutor = Callable[[str, dict[str, Any]], ToolResult]


@dataclass
class ToolCallRecord:
    name: str
    args: dict[str, Any]
    summary: str


@dataclass
class ChatTurn:
    role: str                           # "user" | "assistant"
    content: str


@dataclass
class ChatOutcome:
    text: str
    tool_calls: list[ToolCallRecord]
    model: str


class LLM(Protocol):
    name: str
    available: bool

    def structured(self, system: str, prompt: str, schema: dict[str, Any]) -> dict[str, Any]: ...

    def chat(self, system: str, history: list[ChatTurn], message: str, tools: list[ToolSpec],
             execute: ToolExecutor, max_rounds: int = 5) -> ChatOutcome: ...


class LLMUnavailable(RuntimeError):
    pass


class NullLLM:
    """Stands in when no provider is configured: search still works, the
    planner and the assistant say so honestly."""

    name = "none"
    available = False

    def structured(self, system: str, prompt: str, schema: dict[str, Any]) -> dict[str, Any]:
        raise LLMUnavailable("no language model configured")

    def chat(self, system: str, history: list[ChatTurn], message: str, tools: list[ToolSpec],
             execute: ToolExecutor, max_rounds: int = 5) -> ChatOutcome:
        raise LLMUnavailable("no language model configured")


def json_schema_object(properties: dict[str, Any], required: list[str] | None = None) -> dict[str, Any]:
    return {"type": "object", "properties": properties, "required": required or [], "additionalProperties": False}
