"""Provider-agnostic LLM access. Pick the provider with LLM_PROVIDER:
gemini (Vertex AI, default) | anthropic | openai_compat (vLLM, Ollama, ...)."""

from __future__ import annotations

import logging

from .. import config
from .base import LLM, NullLLM

log = logging.getLogger("glimpse.api.llm")


def build_llm() -> LLM:
    provider = config.LLM_PROVIDER
    try:
        if provider == "gemini":
            from .gemini import GeminiLLM

            return GeminiLLM()
        if provider == "anthropic":
            from .anthropic_ import AnthropicLLM

            return AnthropicLLM()
        if provider == "openai_compat":
            from .openai_compat import OpenAICompatLLM

            return OpenAICompatLLM()
        log.warning("unknown LLM_PROVIDER %r; language features disabled", provider)
    except Exception as e:  # missing credentials, bad config...
        log.warning("LLM provider %s unavailable (%s: %s); language features disabled", provider, type(e).__name__, e)
    return NullLLM()
