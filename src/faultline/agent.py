"""The agent loop: a ReAct-style cycle of model calls and tool calls, bounded by budgets."""

import time
from dataclasses import asdict, dataclass, field
from typing import Any

from faultline.backends import ModelBackend, ModelResponse, ToolCall, Usage
from faultline.executors import Executor
from faultline.prompts import DEFAULT_PROMPT_ID, load_prompt
from faultline.safety.allowlist import UnsafeCommand
from faultline.safety.limits import prepare_output
from faultline.safety.paths import PathDenied
from faultline.safety.redact import redact
from faultline.tools import Tool, ToolError
from faultline.tracing import Tracer

FORCE_FINAL_PROMPT = (
    "The tool budget is used up. Do not call any more tools. Give your best diagnosis now from "
    "the evidence gathered so far, and state your confidence honestly."
)

# Characters per token, rounded down so that estimates err towards more tokens. Log and
# command output tokenises less efficiently than prose.
_CHARS_PER_TOKEN = 3


@dataclass
class AgentConfig:
    max_steps: int = 15  # model calls that may request tools
    max_total_tokens: int = 150_000  # summed over all calls: the cost of the run
    # Size of the conversation in a single call. It must stay below the server's context
    # window with room for the answer, or the server silently drops the oldest messages,
    # including the system prompt.
    max_context_tokens: int = 12_000
    max_invalid_calls: int = 3  # consecutive tool calls that ended in an error
    prompt_id: str = DEFAULT_PROMPT_ID


@dataclass
class RunResult:
    answer: str | None
    steps: int
    stop_reason: (
        str  # "final" | "step_budget" | "token_budget" | "context_budget" | "invalid_calls"
    )
    messages: list[dict[str, Any]] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    tool_calls: int = 0
    tool_errors: int = 0
    redactions: int = 0  # secrets removed from tool output before the model saw it
    run_id: str | None = None


def _assistant_message(resp: ModelResponse) -> dict[str, Any]:
    message: dict[str, Any] = {"role": "assistant", "content": resp.content or ""}
    if resp.tool_calls:
        message["tool_calls"] = [
            {
                "id": c.id,
                "type": "function",
                "function": {"name": c.name, "arguments": c.raw_arguments},
            }
            for c in resp.tool_calls
        ]
    return message


def _execute(call: ToolCall, tools: dict[str, Tool], executor: Executor) -> tuple[str, bool, int]:
    """Run one tool call. Returns (output, ok, redactions).

    Errors are reported to the model, not raised. Every output, errors included, is redacted
    before it is limited, so that truncation can never split a secret from its marker.
    """
    tool = tools.get(call.name)
    try:
        if tool is None:
            raise ToolError(f"unknown tool {call.name!r}. Available tools: {', '.join(tools)}")
        if call.arguments is None:
            raise ToolError(call.parse_error or "invalid arguments")
        output, ok = tool.run(call.arguments, executor), True
    except (ToolError, UnsafeCommand, PathDenied) as e:
        output, ok = f"ERROR: {e}", False
    output, redactions = redact(output)
    return prepare_output(output), ok, redactions


def run_agent(
    symptom: str,
    backend: ModelBackend,
    tools: dict[str, Tool],
    executor: Executor,
    cfg: AgentConfig | None = None,
    tracer: Tracer | None = None,
) -> RunResult:
    cfg = cfg or AgentConfig()
    tracer = tracer or Tracer()
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": load_prompt(cfg.prompt_id)},
        {"role": "user", "content": symptom},
    ]
    schemas = [t.schema for t in tools.values()]
    result = RunResult(answer=None, steps=0, stop_reason="", messages=messages)
    result.run_id = tracer.run_id
    invalid_streak = 0
    started = time.monotonic()

    tracer.emit(
        "run_start",
        symptom=symptom,
        backend=type(backend).__name__,
        model=backend.model,
        reasoning_effort=getattr(backend, "reasoning_effort", None),
        executor=type(executor).__name__,
        config=asdict(cfg),
        tools=schemas,
    )

    def complete(tool_schemas: list[dict[str, Any]] | None) -> ModelResponse:
        call_started = time.monotonic()
        resp = backend.complete(messages, tool_schemas)
        result.usage.prompt_tokens += resp.usage.prompt_tokens
        result.usage.completion_tokens += resp.usage.completion_tokens
        messages.append(_assistant_message(resp))
        tracer.emit(
            "model_call",
            step=result.steps,
            forced_final=tool_schemas is None,
            latency_s=round(time.monotonic() - call_started, 3),
            prompt_tokens=resp.usage.prompt_tokens,
            completion_tokens=resp.usage.completion_tokens,
            content=resp.content,
            reasoning=resp.reasoning,
            tool_calls=[
                {"id": c.id, "name": c.name, "arguments": c.raw_arguments} for c in resp.tool_calls
            ],
        )
        return resp

    def finish(reason: str, answer: str | None) -> RunResult:
        result.stop_reason, result.answer = reason, answer
        tracer.emit(
            "run_end",
            stop_reason=reason,
            answer=answer,
            steps=result.steps,
            tool_calls=result.tool_calls,
            tool_errors=result.tool_errors,
            redactions=result.redactions,
            prompt_tokens=result.usage.prompt_tokens,
            completion_tokens=result.usage.completion_tokens,
            duration_s=round(time.monotonic() - started, 3),
            messages=messages,
        )
        return result

    def force_final(reason: str) -> RunResult:
        messages.append({"role": "user", "content": FORCE_FINAL_PROMPT})
        return finish(reason, complete(None).content)

    def loop() -> RunResult:
        nonlocal invalid_streak
        for step in range(1, cfg.max_steps + 1):
            result.steps = step
            resp = complete(schemas)
            if not resp.tool_calls:
                return finish("final", resp.content)

            # Several calls in one turn are allowed: every tool is read-only.
            new_chars = 0
            for call in resp.tool_calls:
                call_started = time.monotonic()
                output, ok, redactions = _execute(call, tools, executor)
                result.tool_calls += 1
                result.redactions += redactions
                if ok:
                    invalid_streak = 0
                else:
                    invalid_streak += 1
                    result.tool_errors += 1
                new_chars += len(output)
                messages.append({"role": "tool", "tool_call_id": call.id, "content": output})
                tracer.emit(
                    "tool_call",
                    step=step,
                    call_id=call.id,
                    name=call.name,
                    arguments=call.arguments if call.arguments is not None else call.raw_arguments,
                    ok=ok,
                    latency_s=round(time.monotonic() - call_started, 3),
                    redactions=redactions,
                    output=output,
                )

            if invalid_streak >= cfg.max_invalid_calls:
                return finish("invalid_calls", None)
            if result.usage.total > cfg.max_total_tokens:
                return force_final("token_budget")
            # The next call's prompt is this call's prompt and reply plus the new tool output.
            next_prompt = resp.usage.total + new_chars // _CHARS_PER_TOKEN
            if next_prompt > cfg.max_context_tokens:
                return force_final("context_budget")

        return force_final("step_budget")

    try:
        return loop()
    except BaseException as e:
        # Ctrl+C or a crash: end the trace before the exception propagates, so every trace
        # has a run_end event.
        reason = "interrupted" if isinstance(e, KeyboardInterrupt) else "error"
        result.stop_reason = reason
        tracer.emit(
            "run_end",
            stop_reason=reason,
            error=repr(e),
            answer=None,
            steps=result.steps,
            tool_calls=result.tool_calls,
            tool_errors=result.tool_errors,
            redactions=result.redactions,
            prompt_tokens=result.usage.prompt_tokens,
            completion_tokens=result.usage.completion_tokens,
            duration_s=round(time.monotonic() - started, 3),
            messages=messages,
        )
        raise
