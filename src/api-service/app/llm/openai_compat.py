"""Any OpenAI-compatible endpoint (vLLM, Ollama, TGI, ...). This is the path
for a self-hosted open-weights model later: point OPENAI_COMPAT_BASE_URL at
the server and nothing else in the application changes."""

from __future__ import annotations

import base64
import json
import logging
import time
from typing import Any

from openai import OpenAI

from .. import config
from .base import ChatOutcome, ChatTurn, ToolCallRecord, ToolExecutor, ToolSpec

log = logging.getLogger("glimpse.api.llm.openai_compat")


class OpenAICompatLLM:
    available = True

    def __init__(self):
        if not config.OPENAI_COMPAT_BASE_URL or not config.OPENAI_COMPAT_MODEL:
            raise RuntimeError("OPENAI_COMPAT_BASE_URL and OPENAI_COMPAT_MODEL are required")
        self.client = OpenAI(base_url=config.OPENAI_COMPAT_BASE_URL, api_key=config.OPENAI_COMPAT_API_KEY or "none")
        self.model = config.OPENAI_COMPAT_MODEL
        self.name = f"openai_compat/{self.model}"
        log.info("OpenAI-compatible endpoint ready: %s @ %s", self.model, config.OPENAI_COMPAT_BASE_URL)

    def structured(self, system: str, prompt: str, schema: dict[str, Any]) -> dict[str, Any]:
        t0 = time.perf_counter()
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": prompt}],
            response_format={"type": "json_schema", "json_schema": {"name": "plan", "schema": schema}},
            temperature=0,
        )
        log.info("planner %s took %.0f ms", self.model, (time.perf_counter() - t0) * 1000)
        return json.loads(resp.choices[0].message.content or "{}")

    def chat(self, system: str, history: list[ChatTurn], message: str, tools: list[ToolSpec],
             execute: ToolExecutor, max_rounds: int = 5) -> ChatOutcome:
        messages: list[dict[str, Any]] = [{"role": "system", "content": system}]
        messages += [{"role": t.role, "content": t.content} for t in history]
        messages.append({"role": "user", "content": message})
        tool_defs = [{"type": "function", "function": {"name": t.name, "description": t.description, "parameters": t.parameters}} for t in tools]
        records: list[ToolCallRecord] = []

        for _round in range(max_rounds + 1):
            resp = self.client.chat.completions.create(model=self.model, messages=messages, tools=tool_defs, temperature=0.2)
            msg = resp.choices[0].message
            messages.append({"role": "assistant", "content": msg.content or "", "tool_calls": [tc.model_dump() for tc in (msg.tool_calls or [])]})
            if not msg.tool_calls or _round == max_rounds:
                return ChatOutcome((msg.content or "").strip(), records, self.name)
            image_parts: list[dict[str, Any]] = []
            for tc in msg.tool_calls:
                try:
                    args = json.loads(tc.function.arguments or "{}")
                except json.JSONDecodeError:
                    args = {}
                try:
                    result = execute(tc.function.name, args)
                    records.append(ToolCallRecord(tc.function.name, args, result.summary))
                    payload = json.dumps(result.data, default=str)
                    for img in result.images:
                        image_parts.append({"type": "text", "text": img.caption})
                        image_parts.append({"type": "image_url", "image_url": {
                            "url": f"data:{img.mime_type};base64,{base64.standard_b64encode(img.data).decode('ascii')}"}})
                except Exception as e:
                    records.append(ToolCallRecord(tc.function.name, args, f"error: {e}"))
                    payload = json.dumps({"error": f"{type(e).__name__}: {e}"})
                messages.append({"role": "tool", "tool_call_id": tc.id, "content": payload})
            if image_parts:
                messages.append({"role": "user", "content": image_parts})
        return ChatOutcome("", records, self.name)
