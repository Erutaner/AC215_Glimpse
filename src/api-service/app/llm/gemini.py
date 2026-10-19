"""Gemini on Vertex AI (google-genai SDK). Uses the same GCP credentials as
the rest of the project; no extra API key."""

from __future__ import annotations

import json
import logging
import time
from typing import Any

from google import genai
from google.genai import types

from .. import config, gcp
from .base import ChatOutcome, ChatTurn, ToolCallRecord, ToolExecutor, ToolSpec

log = logging.getLogger("glimpse.api.llm.gemini")


def _strip_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Vertex rejects `additionalProperties`; everything else passes through."""
    if isinstance(schema, dict):
        return {k: _strip_schema(v) for k, v in schema.items() if k != "additionalProperties"}
    if isinstance(schema, list):
        return [_strip_schema(v) for v in schema]
    return schema


class GeminiLLM:
    available = True

    def __init__(self):
        gcp.configure_credentials()
        if not config.GCP_PROJECT_ID:
            raise RuntimeError("GCP_PROJECT_ID is required for Gemini on Vertex AI")
        # Fail now, not on the first request: without credentials the app runs with
        # the language features switched off instead of erroring in the UI.
        import google.auth

        google.auth.default()
        self.client = genai.Client(vertexai=True, project=config.GCP_PROJECT_ID, location=config.GEMINI_LOCATION)
        self.model = config.GEMINI_MODEL
        self.fast_model = config.GEMINI_FAST_MODEL
        self.name = f"gemini/{self.model}"
        log.info("Gemini ready: chat=%s planner=%s location=%s", self.model, self.fast_model, config.GEMINI_LOCATION)

    # ---- structured ------------------------------------------------------------

    def structured(self, system: str, prompt: str, schema: dict[str, Any]) -> dict[str, Any]:
        t0 = time.perf_counter()
        cfg = types.GenerateContentConfig(
            system_instruction=system,
            response_mime_type="application/json",
            response_schema=_strip_schema(schema),
            temperature=0.0,
        )
        if "2.5" in self.fast_model:   # planning is simple; skip the thinking phase for latency
            cfg.thinking_config = types.ThinkingConfig(thinking_budget=0)
        resp = self.client.models.generate_content(model=self.fast_model, contents=prompt, config=cfg)
        log.info("planner %s took %.0f ms", self.fast_model, (time.perf_counter() - t0) * 1000)
        return json.loads(resp.text or "{}")

    # ---- chat with tools -------------------------------------------------------

    def chat(self, system: str, history: list[ChatTurn], message: str, tools: list[ToolSpec],
             execute: ToolExecutor, max_rounds: int = 5) -> ChatOutcome:
        contents: list[types.Content] = []
        for turn in history:
            role = "user" if turn.role == "user" else "model"
            contents.append(types.Content(role=role, parts=[types.Part.from_text(text=turn.content)]))
        contents.append(types.Content(role="user", parts=[types.Part.from_text(text=message)]))

        gem_tools = [types.Tool(function_declarations=[
            types.FunctionDeclaration(name=t.name, description=t.description, parameters=_strip_schema(t.parameters))
            for t in tools
        ])]
        thinking = types.ThinkingConfig(thinking_level="low") if self.model.startswith("gemini-3") else None
        cfg = types.GenerateContentConfig(system_instruction=system, tools=gem_tools, temperature=0.2, thinking_config=thinking)
        final_cfg = types.GenerateContentConfig(system_instruction=system, temperature=0.2, thinking_config=thinking)
        records: list[ToolCallRecord] = []

        for _round in range(max_rounds + 1):
            last_round = _round == max_rounds
            if last_round:   # out of tool budget: answer with what was gathered
                contents.append(types.Content(role="user", parts=[types.Part.from_text(
                    text="You have used all your tool calls. Answer the question now from the results above, citing photos as [photo:ID].")]))
            resp = self.client.models.generate_content(model=self.model, contents=contents, config=final_cfg if last_round else cfg)
            candidate = resp.candidates[0] if resp.candidates else None
            if candidate is None or candidate.content is None:
                return ChatOutcome("I could not produce an answer.", records, self.name)
            contents.append(candidate.content)
            calls = [p.function_call for p in (candidate.content.parts or []) if p.function_call]
            if not calls or last_round:
                text = "".join(p.text for p in (candidate.content.parts or []) if p.text)
                return ChatOutcome(text.strip(), records, self.name)

            response_parts: list[types.Part] = []
            image_parts: list[types.Part] = []
            for call in calls:
                args = dict(call.args or {})
                try:
                    result = execute(call.name, args)
                    payload = result.data
                    records.append(ToolCallRecord(call.name, args, result.summary))
                    for img in result.images:
                        image_parts.append(types.Part.from_text(text=img.caption))
                        image_parts.append(types.Part.from_bytes(data=img.data, mime_type=img.mime_type))
                except Exception as e:
                    payload = {"error": f"{type(e).__name__}: {e}"}
                    records.append(ToolCallRecord(call.name, args, f"error: {e}"))
                response_parts.append(types.Part.from_function_response(name=call.name, response={"result": payload}))
            # function responses and images must be separate turns, or Vertex rejects the request
            contents.append(types.Content(role="user", parts=response_parts))
            if image_parts:
                contents.append(types.Content(role="user", parts=[types.Part.from_text(text="Thumbnails of the photos returned above:")] + image_parts))
        return ChatOutcome("", records, self.name)
