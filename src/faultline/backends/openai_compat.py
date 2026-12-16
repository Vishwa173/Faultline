"""Backend for any server that implements the OpenAI chat completions API.

This covers Ollama (``http://localhost:11434/v1``), llama.cpp's server, vLLM and hosted APIs
such as Groq. Only the base URL, model name and API key differ between them.
"""

import json
from typing import Any

from openai import OpenAI

from faultline.backends import ModelResponse, ToolCall, Usage

OLLAMA_URL = "http://localhost:11434/v1"


def parse_arguments(raw: str | None) -> tuple[dict[str, Any] | None, str | None]:
    """Parse a tool call's JSON arguments. Returns (arguments, error)."""
    if not raw or not raw.strip():
        return {}, None
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as e:
        return None, f"arguments are not valid JSON ({e.msg} at position {e.pos})"
    if not isinstance(parsed, dict):
        return None, f"arguments must be a JSON object, got {type(parsed).__name__}"
    return parsed, None


class OpenAICompatBackend:
    def __init__(
        self,
        model: str,
        base_url: str = OLLAMA_URL,
        api_key: str = "ollama",  # Ollama ignores the key, but the client requires one.
        temperature: float = 0.0,
        timeout: float = 300.0,
    ):
        self.model = model
        self.temperature = temperature
        self.client = OpenAI(base_url=base_url, api_key=api_key, timeout=timeout)

    def complete(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None
    ) -> ModelResponse:
        kwargs: dict[str, Any] = {}
        if tools:
            kwargs["tools"] = tools
        response = self.client.chat.completions.create(
            model=self.model, messages=messages, temperature=self.temperature, **kwargs
        )
        message = response.choices[0].message

        calls = []
        for i, call in enumerate(message.tool_calls or []):
            arguments, error = parse_arguments(call.function.arguments)
            calls.append(
                ToolCall(
                    # Some servers omit the id; the conversation needs one to pair results.
                    id=call.id or f"call_{i}",
                    name=call.function.name,
                    raw_arguments=call.function.arguments or "{}",
                    arguments=arguments,
                    parse_error=error,
                )
            )

        usage = Usage()
        if response.usage:
            usage = Usage(response.usage.prompt_tokens, response.usage.completion_tokens)
        return ModelResponse(content=message.content, tool_calls=calls, usage=usage)
