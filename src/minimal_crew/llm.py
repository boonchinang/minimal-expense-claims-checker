"""Shared LLM construction, from environment variables only.

Extracted from the topic-crew file in minimal-crew; the topic crew itself
was not carried over. No credentials live in the repo.
"""

from __future__ import annotations

import os
from typing import Any
from urllib.parse import urlparse

from crewai import LLM

DEFAULT_MODEL = "gemini/gemini-3.5-flash-lite"


def resolve_model() -> str:
    """Return the active model id resolved from environment variables."""
    gemini_key = os.getenv("GEMINI_API_KEY")
    openrouter_key = os.getenv("OPENROUTER_API_KEY")
    default_model = (
        "gemini/gemini-3.5-flash-lite"
        if gemini_key
        else "openrouter/google/gemini-3.5-flash-lite"
        if openrouter_key
        else DEFAULT_MODEL
    )
    return os.getenv("LLM_MODEL") or os.getenv("ANTHROPIC_MODEL") or default_model


def build_llm(temperature: float = 0.3) -> LLM:
    """Build the shared LLM from environment variables.

    Resolution order:
      LLM_MODEL / LLM_BASE_URL / LLM_API_KEY
        -> Provider-specific keys (GEMINI_API_KEY, OPENROUTER_API_KEY, etc.)
        -> ANTHROPIC_* / OPENAI_API_KEY fallbacks
    """
    gemini_key = os.getenv("GEMINI_API_KEY")
    openrouter_key = os.getenv("OPENROUTER_API_KEY")

    model = resolve_model()
    base_url = os.getenv("LLM_BASE_URL") or os.getenv("ANTHROPIC_BASE_URL")
    api_key = (
        os.getenv("LLM_API_KEY")
        or gemini_key
        or openrouter_key
        or os.getenv("ANTHROPIC_AUTH_TOKEN")
        or os.getenv("ANTHROPIC_API_KEY")
        or os.getenv("OPENAI_API_KEY")
    )

    if not api_key:
        raise RuntimeError(
            "No LLM API key found. Set LLM_API_KEY, GEMINI_API_KEY, or "
            "OPENROUTER_API_KEY in the environment before running."
        )

    # Automatically supply OpenRouter's base URL if an OpenRouter key/model is used
    # without an explicit LLM_BASE_URL
    if not base_url and (openrouter_key or model.startswith("openrouter/")):
        base_url = "https://openrouter.ai/api/v1"

    # Gemini's OpenAI-compatible endpoint rejects CrewAI's native tool calls
    # (400 INVALID_ARGUMENT / missing thought_signature). Route Google's host
    # through the native google-genai client instead.
    if base_url and urlparse(base_url).hostname == "generativelanguage.googleapis.com":
        base_url = None
        if model.startswith("openai/gemini"):
            model = model.split("/", 1)[1]

    if base_url:
        base_url = base_url.rstrip("/")
        if not base_url.endswith("/v1"):
            base_url = f"{base_url}/v1"
        known_prefixes = {
            "openai",
            "anthropic",
            "deepseek",
            "ollama",
            "openrouter",
            "gemini",
        }
        prefix = model.split("/", 1)[0] if "/" in model else None
        if prefix not in known_prefixes:
            model = f"openai/{model}"

    llm_kwargs: dict[str, Any] = {}
    native_gemini = not base_url and (model.startswith("gemini/") or model.startswith("gemini-"))
    if "gemini-" in model:
        llm_kwargs["reasoning_effort"] = "low"
    if native_gemini:
        level = os.getenv("LLM_THINKING_LEVEL", "low").strip().lower()
        if level not in {"low", "medium", "high"}:
            level = "low"
        from google.genai import types as genai_types

        llm_kwargs["thinking_config"] = genai_types.ThinkingConfig(
            thinking_level=level
        )

    return LLM(
        model=model,
        base_url=base_url,
        api_key=api_key,
        temperature=temperature,
        # Without this CrewAI assumes an 8k window for an unknown model id, which
        # makes its context budgeting needlessly pessimistic.
        context_window_size=int(os.getenv("LLM_CONTEXT_WINDOW", "131072")),
        # Stream so token-level output can be relayed to the browser live.
        stream=True,
        **llm_kwargs,
    )
