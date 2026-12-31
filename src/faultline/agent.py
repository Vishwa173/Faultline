"""The agent loop: a ReAct-style cycle of model calls and tool calls, bounded by budgets.

A run ends when the model submits a valid diagnosis with ``submit_diagnosis``, or when a budget
is used up. A reply without a tool call never ends a run: answers are always structured, and an
answer written next to further tool calls cannot be mistaken for, or lost among, those calls.
"""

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
from faultline.schema import Diagnosis, is_grounded
from faultline.tools import Tool, ToolError
from faultline.tools.submit import SUBMIT_TOOL, SUBMITTED, SubmitDiagnosis
from faultline.tracing import Tracer

FORCE_FINAL_PROMPT = (
    "The budget is used up. Call submit_diagnosis now with your best diagnosis from the evidence "
    "gathered so far, and state your confidence honestly. No other tool is available."
)
NO_TOOL_CALL_PROMPT = (
    "Your reply did not call a tool, so the run has not ended. To finish, call submit_diagnosis "
    "with your report. To keep investigating, call another tool."
)
SKIPPED_SAME_TURN = "Not run: submit_diagnosis in the same turn ended the run."
SKIPPED_FORCED = "Not run: only submit_diagnosis is available now."

# Model calls allowed for the final submission once a budget is used up. The second attempt lets
# the model correct an invalid report.
FORCED_ATTEMPTS = 2

# Characters per token, rounded down so that estimates err towards more tokens. Log and
# command output tokenises less efficiently than prose.
_CHARS_PER_TOKEN = 3


@dataclass
class AgentConfig:
    max_steps: int = 15  # model calls that may request tools
    max_total_tokens: int = 150_000  # summed over all calls: the cost of the run
    # Size of the conversation in a single call. It must stay below the server's context
    # window with room for the answer, or the server rejects the request.
    max_context_tokens: int = 12_000
    # Consecutive failed tool calls, or replies without a tool call, before the run stops.
    max_invalid_calls: int = 3
    prompt_id: str = DEFAULT_PROMPT_ID


@dataclass
class RunResult:
    answer: str | None  # the report as text: the rendered diagnosis, or unstructured text
    steps: int
    stop_reason: str  # "submitted" or the budget that ended the run, e.g. "step_budget"
    messages: list[dict[str, Any]] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    diagnosis: Diagnosis | None = None
    # For each evidence item: whether its quote appears in this run's tool output.
    evidence_grounded: list[bool] = field(default_factory=list)
    tool_calls: int = 0
    tool_errors: int = 0
    text_replies: int = 0  # replies without a tool call
    redactions: int = 0  # secrets removed from tool output before the model saw it
    run_id: str | None = None


def _assistant_message(resp: ModelResponse) -> dict[str, Any]:
    message: dict[str, Any] = {"role": "assistant", "content": resp.content or ""}
    if resp.tool_calls:
        message["tool_calls"] = [
            {
                **c.extra,
                "id": c.id,
                "type": "function",
                "function": {"name": c.name, "arguments": c.raw_arguments},
            }
            for c in resp.tool_calls
        ]
    if resp.raw is not None:
        message["raw"] = resp.raw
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


def _find_submission(
    calls: list[ToolCall], submit: SubmitDiagnosis
) -> tuple[ToolCall | None, Diagnosis | None, str | None]:
    """Return the first valid submission among ``calls``, or the first submission error."""
    error = None
    for call in calls:
        if call.name != SUBMIT_TOOL:
            continue
        try:
            return call, submit.parse(call.arguments), None
        except ToolError as e:
            error = error or str(e)
    return None, None, error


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
    submit = tools.get(SUBMIT_TOOL)
    if not isinstance(submit, SubmitDiagnosis):
        raise ValueError(f"the tools must include {SUBMIT_TOOL}, the only way to end a run")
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

    def complete(tool_schemas: list[dict[str, Any]], forced: bool = False) -> ModelResponse:
        call_started = time.monotonic()
        resp = backend.complete(messages, tool_schemas)
        result.usage.prompt_tokens += resp.usage.prompt_tokens
        result.usage.completion_tokens += resp.usage.completion_tokens
        messages.append(_assistant_message(resp))
        tracer.emit(
            "model_call",
            step=result.steps,
            forced_final=forced,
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

    def reply(call: ToolCall, output: str, ok: bool, step: int, **extra: Any) -> None:
        """Answer one tool call in the conversation and the trace."""
        messages.append({"role": "tool", "tool_call_id": call.id, "content": output})
        tracer.emit(
            "tool_call",
            step=step,
            call_id=call.id,
            name=call.name,
            arguments=call.arguments if call.arguments is not None else call.raw_arguments,
            ok=ok,
            output=output,
            **extra,
        )

    def run_end_fields() -> dict[str, Any]:
        return {
            "stop_reason": result.stop_reason,
            "answer": result.answer,
            "diagnosis": result.diagnosis.model_dump() if result.diagnosis else None,
            "evidence_grounded": result.evidence_grounded,
            "steps": result.steps,
            "tool_calls": result.tool_calls,
            "tool_errors": result.tool_errors,
            "text_replies": result.text_replies,
            "redactions": result.redactions,
            "prompt_tokens": result.usage.prompt_tokens,
            "completion_tokens": result.usage.completion_tokens,
            "duration_s": round(time.monotonic() - started, 3),
            "messages": messages,
        }

    def finish(reason: str, answer: str | None) -> RunResult:
        result.stop_reason, result.answer = reason, answer
        tracer.emit("run_end", **run_end_fields())
        return result

    def accept(
        resp: ModelResponse, chosen: ToolCall, diagnosis: Diagnosis, skipped_note: str, reason: str
    ) -> RunResult:
        """End the run with a valid submission. Other calls in the turn are answered, not run."""
        # Grounding is checked against the evidence gathered before this turn.
        outputs = [m["content"] for m in messages if m["role"] == "tool"]
        for call in resp.tool_calls:
            if call is chosen:
                reply(call, SUBMITTED, True, result.steps)
            else:
                reply(call, skipped_note, False, result.steps, skipped=True)
        result.tool_calls += 1
        result.diagnosis = diagnosis
        result.evidence_grounded = [is_grounded(e.quote, outputs) for e in diagnosis.evidence]
        return finish(reason, diagnosis.to_markdown(result.evidence_grounded))

    def force_final(reason: str) -> RunResult:
        """Ask for a submission with no other tool available, allowing one correction."""
        messages.append({"role": "user", "content": FORCE_FINAL_PROMPT})
        text = None
        for _ in range(FORCED_ATTEMPTS):
            resp = complete([submit.schema], forced=True)
            text = resp.content or text
            chosen, diagnosis, error = _find_submission(resp.tool_calls, submit)
            if chosen is not None and diagnosis is not None:
                return accept(resp, chosen, diagnosis, SKIPPED_FORCED, reason)
            if not resp.tool_calls:
                break  # a text reply: keep it as an unstructured answer
            for call in resp.tool_calls:
                if call.name == SUBMIT_TOOL:
                    reply(call, f"ERROR: {error or call.parse_error}", False, result.steps)
                    result.tool_calls += 1
                    result.tool_errors += 1
                else:
                    reply(call, SKIPPED_FORCED, False, result.steps, skipped=True)
        return finish(reason, text.strip() if text and text.strip() else None)

    def loop() -> RunResult:
        nonlocal invalid_streak
        for step in range(1, cfg.max_steps + 1):
            result.steps = step
            resp = complete(schemas)

            new_chars = 0
            if not resp.tool_calls:
                # Plain text never ends a run; the model is told how to finish.
                result.text_replies += 1
                invalid_streak += 1
                messages.append({"role": "user", "content": NO_TOOL_CALL_PROMPT})
                new_chars += len(NO_TOOL_CALL_PROMPT)
            else:
                # A valid submission ends the run before anything else in the turn is run.
                chosen, diagnosis, _ = _find_submission(resp.tool_calls, submit)
                if chosen is not None and diagnosis is not None:
                    return accept(resp, chosen, diagnosis, SKIPPED_SAME_TURN, "submitted")

                # Several calls in one turn are allowed: every tool is read-only.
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
                    reply(
                        call,
                        output,
                        ok,
                        step,
                        latency_s=round(time.monotonic() - call_started, 3),
                        redactions=redactions,
                    )

            if invalid_streak >= cfg.max_invalid_calls:
                # The evidence gathered before the streak may still support a diagnosis.
                return force_final("invalid_calls")
            if result.usage.total > cfg.max_total_tokens:
                return force_final("token_budget")
            # The next call's prompt is this call's prompt and reply plus the new messages.
            next_prompt = resp.usage.total + new_chars // _CHARS_PER_TOKEN
            if next_prompt > cfg.max_context_tokens:
                return force_final("context_budget")

        return force_final("step_budget")

    try:
        return loop()
    except BaseException as e:
        # Ctrl+C or a crash: end the trace before the exception propagates, so every trace
        # has a run_end event.
        result.stop_reason = "interrupted" if isinstance(e, KeyboardInterrupt) else "error"
        tracer.emit("run_end", error=repr(e), **run_end_fields())
        raise
