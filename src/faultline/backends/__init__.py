"""Model backends: a provider-independent interface to chat models with tool calling.

Messages use the OpenAI chat format throughout the agent. Each backend converts that format to
its provider's wire format and returns a normalised ``ModelResponse``, so the agent loop never
handles provider-specific details.
"""

from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass
class ToolCall:
    """One tool call requested by the model."""

    id: str
    name: str
    raw_arguments: str
    """The arguments exactly as the model produced them; echoed back in the conversation."""
    arguments: dict[str, Any] | None
    """The parsed arguments, or None if ``raw_arguments`` is not a JSON object."""
    parse_error: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)
    """Provider-specific fields of the call, such as Gemini's thought signature. They are
    echoed back unchanged with the call, because some providers reject a conversation
    without them."""


@dataclass
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0

    @property
    def total(self) -> int:
        return self.prompt_tokens + self.completion_tokens


@dataclass
class ModelResponse:
    content: str | None
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    reasoning: str | None = None
    """Hidden reasoning ("thinking"), if the model produced any. Recorded in traces but not
    sent back to the model."""
    raw: str | None = None
    """The reply exactly as generated, for backends that complete raw prompts. The agent keeps
    it on the assistant message, so the next prompt and the RL step use the model's own text
    rather than a re-rendering of its parsed tool calls."""


class ModelBackend(Protocol):
    """Anything that can complete a conversation, optionally with tools."""

    model: str

    def complete(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None
    ) -> ModelResponse: ...
