"""Backend for llama.cpp's server, completing raw prompts rendered as Ollama renders them.

The RL rollouts use it. The policy changes every step, and Ollama no longer loads LoRA adapters
(removed in 0.34.1), while llama.cpp's server does. Its chat endpoint would render prompts with
the model's own Jinja template, which differs from Ollama's renderer in tokens that matter
(:mod:`faultline.train.render`). So this backend renders the prompt itself, sends it to the raw
``/completion`` endpoint, and parses the reply's tool calls as Ollama's Qwen3.5 parser does.

Past assistant turns keep their empty think block, as in SFT training
(``think_before_assistant``). The text the policy generated against is then exactly the text the
RL step trains on, which on-policy GRPO assumes.
"""

import json
import re
import time
from typing import Any

import httpx

from faultline.backends import ModelResponse, ToolCall, Usage
from faultline.train.render import IM_END, render

_TOOL_CALL = re.compile(r"<tool_call>\s*(.*?)\s*(?:</tool_call>|$)", re.S)
_FUNCTION = re.compile(r"<function=([^>\n]+)>\s*(.*?)\s*(?:</function>|$)", re.S)
_PARAMETER = re.compile(r"<parameter=([^>\n]+)>\n?(.*?)\n?</parameter>", re.S)


def _types(schema: dict[str, Any]) -> list[str]:
    if "type" in schema:
        t = schema["type"]
        return t if isinstance(t, list) else [t]
    return [s["type"] for s in schema.get("anyOf", []) if "type" in s]


def parse_value(raw: str, schema: dict[str, Any] | None) -> Any:
    """A parameter's text as a typed value, by its schema type (Ollama's parser does the same).

    Strings stay text. ``null`` is None where the schema allows it. Other types are read as JSON
    and fall back to the text, so a malformed value reaches the tool's own validation, which
    tells the model what was wrong."""
    types = _types(schema or {})
    if raw == "null" and "null" in types:
        return None
    if types and set(types) <= {"string", "null"}:
        return raw
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return raw


def parse_reply(text: str, tools: list[dict[str, Any]] | None) -> tuple[str, list[ToolCall]]:
    """Split a raw reply into its text and its tool calls."""
    schemas = {t["function"]["name"]: t["function"]["parameters"] for t in tools or []}
    start = text.find("<tool_call>")
    content = (text if start < 0 else text[:start]).strip()
    calls = []
    for i, block in enumerate(_TOOL_CALL.findall(text if start >= 0 else "")):
        fn = _FUNCTION.search(block)
        if fn is None:
            calls.append(ToolCall(f"call_{i}", "", block, None, "no <function=...> block"))
            continue
        name, body = fn.group(1).strip(), fn.group(2)
        props = schemas.get(name, {}).get("properties", {})
        args = {
            p.strip(): parse_value(v, props.get(p.strip())) for p, v in _PARAMETER.findall(body)
        }
        calls.append(ToolCall(f"call_{i}", name, json.dumps(args), args))
    return content, calls


class LlamaCppBackend:
    def __init__(
        self,
        model: str,
        base_url: str = "http://127.0.0.1:8080",
        temperature: float = 1.0,
        max_tokens: int = 2048,
        timeout: float = 600.0,
        retries: int = 3,
        transport: httpx.BaseTransport | None = None,
    ):
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.retries = retries
        self.http = httpx.Client(base_url=base_url.rstrip("/"), timeout=timeout,
                                 transport=transport)  # fmt: skip

    def prompt(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None) -> str:
        return render(messages, tools or [], think_before_assistant=True,
                      add_generation_prompt=True)  # fmt: skip

    def complete(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None
    ) -> ModelResponse:
        body = {
            "prompt": self.prompt(messages, tools),
            "n_predict": self.max_tokens,
            # Plain sampling from the policy: top-k, top-p and penalties would make the
            # sampled distribution differ from the one the RL step differentiates.
            "temperature": self.temperature,
            "top_k": 0,
            "top_p": 1.0,
            "min_p": 0.0,
            "repeat_penalty": 1.0,
            "stop": [IM_END],
            "cache_prompt": True,
        }
        data = self._post(body)
        content, calls = parse_reply(data["content"], tools)
        usage = Usage(data.get("tokens_evaluated", 0), data.get("tokens_predicted", 0))
        return ModelResponse(
            content=content or None, tool_calls=calls, usage=usage, raw=data["content"]
        )

    def _post(self, body: dict[str, Any]) -> dict[str, Any]:
        delay = 1.0
        for attempt in range(self.retries + 1):
            try:
                resp = self.http.post("/completion", json=body)
                if resp.status_code == 200:
                    return resp.json()
                if resp.status_code < 500 or attempt == self.retries:
                    resp.raise_for_status()
            except (httpx.TransportError, json.JSONDecodeError):  # a truncated body: retry
                if attempt == self.retries:
                    raise
            time.sleep(delay)
            delay *= 2
        raise AssertionError("unreachable")
