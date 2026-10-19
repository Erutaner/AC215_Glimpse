"""Claude via the Anthropic API (official `anthropic` SDK).

Set LLM_PROVIDER=anthropic and ANTHROPIC_API_KEY. Model defaults to
claude-opus-5-5. Server-side refusal fallbacks are enabled by default so a
safety decline is re-run on a fallback model inside the same call."""

from __future__ import annotations

import base64
import json
import logging
import time
from typing import Any

import anthropic

from .. import config
from .base import ChatOutcome, ChatTurn, ToolCallRecord, ToolExecutor, ToolSpec

log = logging.getLogger("glimpse.api.llm.anthropic")

DEFAULT_MODEL = "claude-opus-5-5"


class AnthropicLLM:
    available = True

    def __init__(self):
        if not config.ANTHROPIC_API_KEY:
            raise RuntimeError("ANTHROPIC_API_KEY is required for LLM_PROVIDER=anthropic")
        self.client = anthropic.Anthropic(api_key=config.ANTHROPIC_API_KEY)
        self.model = config.ANTHROPIC_MODEL or DEFAULT_MODEL
        self.name = f"anthropic/{self.model}"
        log.info("Anthropic ready: %s", self.model)

    def _create(self, **kwargs):
        return self.client.beta.messages.create(
            model=self.model,
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            **kwargs,
        )

    # ---- structured ------------------------------------------------------------

    def structured(self, system: str, prompt: str, schema: dict[str, Any]) -> dict[str, Any]:
        t0 = time.perf_counter()
        response = self._create(
            max_tokens=2048,
            system=system,
            output_config={"effort": "low", "format": {"type": "json_schema", "schema": schema}},
            messages=[{"role": "user", "content": prompt}],
        )
        if response.stop_reason == "refusal":
            raise RuntimeError("the model declined to plan this query")
        text = next(b.text for b in response.content if b.type == "text")
        log.info("planner %s took %.0f ms", self.model, (time.perf_counter() - t0) * 1000)
        return json.loads(text)

    # ---- chat with tools -------------------------------------------------------

    def chat(self, system: str, history: list[ChatTurn], message: str, tools: list[ToolSpec],
             execute: ToolExecutor, max_rounds: int = 5) -> ChatOutcome:
        messages: list[dict[str, Any]] = [{"role": t.role, "content": t.content} for t in history]
        messages.append({"role": "user", "content": message})
        tool_defs = [{"name": t.name, "description": t.description, "input_schema": t.parameters} for t in tools]
        records: list[ToolCallRecord] = []

        for _round in range(max_rounds + 1):
            response = self._create(
                max_tokens=16000,
                system=system,
                output_config={"effort": "medium"},
                tools=tool_defs,
                messages=messages,
            )
            if response.stop_reason == "refusal":
                return ChatOutcome("I can't help with that request.", records, self.name)
            messages.append({"role": "assistant", "content": response.content})
            tool_uses = [b for b in response.content if b.type == "tool_use"]
            if response.stop_reason != "tool_use" or not tool_uses or _round == max_rounds:
                text = "".join(b.text for b in response.content if b.type == "text")
                return ChatOutcome(text.strip(), records, self.name)

            results: list[dict[str, Any]] = []
            for block in tool_uses:
                args = dict(block.input or {})
                try:
                    result = execute(block.name, args)
                    records.append(ToolCallRecord(block.name, args, result.summary))
                    content: list[dict[str, Any]] = [{"type": "text", "text": json.dumps(result.data, default=str)}]
                    for img in result.images:
                        content.append({"type": "text", "text": img.caption})
                        content.append({
                            "type": "image",
                            "source": {"type": "base64", "media_type": img.mime_type,
                                       "data": base64.standard_b64encode(img.data).decode("ascii")},
                        })
                    results.append({"type": "tool_result", "tool_use_id": block.id, "content": content})
                except Exception as e:
                    records.append(ToolCallRecord(block.name, args, f"error: {e}"))
                    results.append({"type": "tool_result", "tool_use_id": block.id,
                                    "content": f"Error: {type(e).__name__}: {e}", "is_error": True})
            messages.append({"role": "user", "content": results})
        return ChatOutcome("", records, self.name)
