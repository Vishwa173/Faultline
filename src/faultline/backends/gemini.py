"""Settings for Google's Gemini API, reached through its OpenAI-compatible endpoint.

Gemini needs no separate client: ``OpenAICompatBackend`` talks to it once given these
settings. Three differences from a local server matter:

- Thought signatures. Gemini 3 and later attach an opaque signature to the first tool call of
  a turn and reject the next request (HTTP 400) if it is not sent back. The backend keeps such
  provider fields in ``ToolCall.extra`` and the agent echoes them with the call.
- Reasoning cannot be turned off on Gemini 3 and later; ``reasoning_effort`` only lowers it.
- Rate limits. The free tier allows only a few requests per minute, so the client retries
  rate-limit errors with backoff, and requests can be spaced out with ``min_interval_s``.

The tool outputs in the conversation are sent to Google. They are redacted before the model
sees them, but runs should target test containers, not a machine with private data.
"""

GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
GEMINI_KEY_ENV = "GEMINI_API_KEY"
GEMINI_DEFAULT_MODEL = "gemini-3.5-flash-lite"
GEMINI_MAX_RETRIES = 6
