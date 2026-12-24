"""Builds a model backend from user-facing settings; shared by the CLI and the benchmark."""

import os
from enum import StrEnum

from faultline.backends.gemini import (
    GEMINI_DEFAULT_MODEL,
    GEMINI_KEY_ENV,
    GEMINI_MAX_RETRIES,
    GEMINI_URL,
)
from faultline.backends.openai_compat import OLLAMA_URL, OpenAICompatBackend

OLLAMA_DEFAULT_MODEL = "qwen3.5:4b"


class Provider(StrEnum):
    ollama = "ollama"
    gemini = "gemini"


class BackendConfigError(Exception):
    """The settings cannot make a backend, e.g. an API key is missing."""


def default_model(provider: Provider) -> str:
    return GEMINI_DEFAULT_MODEL if provider is Provider.gemini else OLLAMA_DEFAULT_MODEL


def make_backend(
    provider: Provider,
    model: str | None = None,
    base_url: str | None = None,
    think: bool | None = None,
    min_interval: float = 0.0,
    temperature: float | None = None,
) -> OpenAICompatBackend:
    """``temperature`` None keeps each provider's default: 0 for local models, the server's
    own default for Gemini (Google advises against lowering it for Gemini 3 and later)."""
    if provider is Provider.gemini:
        api_key = os.environ.get(GEMINI_KEY_ENV)
        if not api_key:
            raise BackendConfigError(f"Set {GEMINI_KEY_ENV} to use Gemini.")
        # Gemini 3 and later cannot turn reasoning off; "minimal" is the lowest level.
        effort = {None: None, True: "high", False: "minimal"}[think]
        return OpenAICompatBackend(
            model or GEMINI_DEFAULT_MODEL,
            base_url=base_url or GEMINI_URL,
            api_key=api_key,
            # Google advises the default temperature for Gemini 3 and later.
            temperature=temperature,
            reasoning_effort=effort,
            max_retries=GEMINI_MAX_RETRIES,
            min_interval_s=min_interval,
        )
    return OpenAICompatBackend(
        model or OLLAMA_DEFAULT_MODEL,
        base_url=base_url or OLLAMA_URL,
        api_key=os.environ.get("FAULTLINE_API_KEY", "ollama"),
        temperature=0.0 if temperature is None else temperature,
        reasoning_effort=None if think else "none",
        min_interval_s=min_interval,
    )
