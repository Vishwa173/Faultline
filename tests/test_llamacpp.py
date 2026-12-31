"""The llama.cpp raw-completion backend: reply parsing, the request, and exact replay of a run."""

import json

import httpx
import pytest
from test_agent import FakeExecutor

from faultline.agent import AgentConfig, run_agent
from faultline.backends.llamacpp import LlamaCppBackend, parse_reply, parse_value
from faultline.tools import default_tools
from faultline.train.render import IM_END, render
from faultline.train.sft_data import to_chat_messages

TOOLS = [t.schema for t in default_tools().values()]


def call(name: str, **params: str) -> str:
    body = "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in params.items())
    return f"<tool_call>\n<function={name}>\n{body}</function>\n</tool_call>"


def test_strings_stay_text_and_keep_their_lines():
    text = call("run_command", command="journalctl -u web\n  | tail", reason="look")
    content, calls = parse_reply(text, TOOLS)
    assert content == "" and len(calls) == 1
    assert calls[0].name == "run_command"
    assert calls[0].arguments == {"command": "journalctl -u web\n  | tail", "reason": "look"}
    assert json.loads(calls[0].raw_arguments) == calls[0].arguments


def test_typed_parameters_follow_the_schema():
    text = call("read_file", path="/etc/x.conf", start_line="12", max_lines="40")
    assert parse_reply(text, TOOLS)[1][0].arguments == {
        "path": "/etc/x.conf", "start_line": 12, "max_lines": 40,
    }  # fmt: skip
    evidence = '[{"source": "systemctl status web", "quote": "Active: failed"}]'
    args = parse_reply(call("submit_diagnosis", evidence=evidence), TOOLS)[1][0].arguments
    assert args["evidence"] == [{"source": "systemctl status web", "quote": "Active: failed"}]


def test_nullable_parameters_and_malformed_values():
    schema = {"anyOf": [{"type": "string"}, {"type": "null"}]}
    assert parse_value("null", schema) is None and parse_value("web", schema) == "web"
    # Not JSON: left as text, so the tool's own validation reports the problem to the model.
    assert parse_value("[{broken", {"type": "array"}) == "[{broken"


def test_text_before_the_call_is_content_and_several_calls_parse():
    text = (
        "Checking two things.\n\n"
        + call("run_command", command="id")
        + "\n"
        + call("run_command", command="uptime")
    )
    content, calls = parse_reply(text, TOOLS)
    assert content == "Checking two things."
    assert [c.arguments["command"] for c in calls] == ["id", "uptime"]
    assert [c.id for c in calls] == ["call_0", "call_1"]


def test_no_call_and_a_call_without_a_function():
    assert parse_reply("I think it is DNS.", TOOLS) == ("I think it is DNS.", [])
    calls = parse_reply("<tool_call>\nrun_command id\n</tool_call>", TOOLS)[1]
    assert calls[0].arguments is None and calls[0].parse_error


class Server:
    """A fake llama.cpp server that replies with scripted raw texts."""

    def __init__(self, *replies: str):
        self.replies = list(replies)
        self.bodies: list[dict] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/completion"
        body = json.loads(request.content)
        self.bodies.append(body)
        text = self.replies[min(len(self.bodies), len(self.replies)) - 1]
        return httpx.Response(200, json={"content": text, "tokens_evaluated": 100,
                                         "tokens_predicted": 20})  # fmt: skip


def backend(server: Server) -> LlamaCppBackend:
    return LlamaCppBackend("policy", transport=httpx.MockTransport(server))


def test_request_renders_the_prompt_and_samples_plainly():
    server = Server(call("run_command", command="id"))
    messages = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]
    resp = backend(server).complete(messages, TOOLS)
    body = server.bodies[0]
    assert body["prompt"] == render(messages, TOOLS, think_before_assistant=True,
                                    add_generation_prompt=True)  # fmt: skip
    assert body["stop"] == [IM_END] and body["top_k"] == 0 and body["top_p"] == 1.0
    assert resp.raw == call("run_command", command="id")
    assert resp.usage.prompt_tokens == 100 and resp.usage.completion_tokens == 20


def test_a_run_replays_exactly_the_text_the_model_generated():
    """The RL step trains on the rendered conversation, so it must contain each generated reply
    verbatim, and every prompt sent during the run must be a prefix of it."""
    report = {
        "root_cause": "root cause: X",
        "category": "systemd",
        "evidence": [{"source": "systemctl status web", "quote": "Active: failed"}],
        "fix": [{"command": "systemctl restart web", "explanation": "restart it"}],
        "verify": "systemctl is-active web",
        "confidence": "high",
    }
    # Not the canonical rendering: parameters reordered, odd spacing, JSON with spaces.
    first = "Look first.\n\n" + call("run_command", reason="see", command="systemctl status web")
    final = call(
        "submit_diagnosis",
        **{k: json.dumps(v) if isinstance(v, list) else v for k, v in reversed(report.items())},
    )
    server = Server(first, final)
    run = run_agent("web is down", backend(server), default_tools(), FakeExecutor(),
                    AgentConfig(max_steps=5))  # fmt: skip
    assert run.stop_reason == "submitted"
    text = render(to_chat_messages(run.messages), TOOLS, think_before_assistant=True)
    for reply in (first, final):
        assert reply + IM_END in text
    for body in server.bodies:
        assert text.startswith(body["prompt"])


@pytest.mark.parametrize("status", [500, 503])
def test_server_errors_are_retried(status, monkeypatch):
    monkeypatch.setattr("faultline.backends.llamacpp.time.sleep", lambda _s: None)
    replies = iter([httpx.Response(status), httpx.Response(200, json={"content": "ok"})])
    b = LlamaCppBackend("p", transport=httpx.MockTransport(lambda _r: next(replies)))
    assert b.complete([{"role": "user", "content": "u"}]).content == "ok"


def test_client_errors_are_not_retried():
    b = LlamaCppBackend("p", transport=httpx.MockTransport(lambda _r: httpx.Response(400)))
    with pytest.raises(httpx.HTTPStatusError):
        b.complete([{"role": "user", "content": "u"}])


def test_a_truncated_reply_is_retried(monkeypatch):
    monkeypatch.setattr("faultline.backends.llamacpp.time.sleep", lambda _s: None)
    replies = iter([httpx.Response(200, content=b""), httpx.Response(200, json={"content": "ok"})])
    b = LlamaCppBackend("p", transport=httpx.MockTransport(lambda _r: next(replies)))
    assert b.complete([{"role": "user", "content": "u"}]).content == "ok"
