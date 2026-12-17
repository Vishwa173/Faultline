from openai.types.chat import ChatCompletion

from faultline.backends import openai_compat
from faultline.backends.openai_compat import OpenAICompatBackend


def fake_completion(message: dict) -> ChatCompletion:
    return ChatCompletion.model_validate(
        {
            "id": "x",
            "object": "chat.completion",
            "created": 0,
            "model": "m",
            "choices": [{"index": 0, "finish_reason": "stop", "message": message}],
            "usage": {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10},
        }
    )


def backend_returning(message: dict, **kwargs):
    backend = OpenAICompatBackend("m", **kwargs)
    sent = {}

    def create(**request):
        sent.update(request)
        return fake_completion(message)

    backend.client.chat.completions.create = create
    return backend, sent


def test_tool_calls_are_parsed_and_reasoning_kept():
    message = {
        "role": "assistant",
        "content": "",
        "reasoning": "check the unit first",
        "tool_calls": [
            {
                "id": "",
                "type": "function",
                "function": {"name": "run_command", "arguments": '{"a": 1}'},
            },
            {"id": "b", "type": "function", "function": {"name": "x", "arguments": "{oops"}},
        ],
    }
    backend, _ = backend_returning(message)
    resp = backend.complete([{"role": "user", "content": "hi"}])

    first, second = resp.tool_calls
    assert (first.id, first.name, first.arguments) == ("call_0", "run_command", {"a": 1})
    assert second.arguments is None and "not valid JSON" in second.parse_error
    assert resp.reasoning == "check the unit first"
    assert (resp.usage.prompt_tokens, resp.usage.completion_tokens) == (7, 3)


def test_reasoning_effort_is_sent_only_when_set():
    backend, sent = backend_returning({"role": "assistant", "content": "hi"})
    backend.complete([])
    assert "reasoning_effort" not in sent

    backend, sent = backend_returning(
        {"role": "assistant", "content": "hi"}, reasoning_effort="none"
    )
    backend.complete([])
    assert sent["reasoning_effort"] == "none"


def test_provider_fields_on_tool_calls_are_kept():
    signature = {"google": {"thought_signature": "c2lnbmF0dXJl"}}
    message = {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "a",
                "type": "function",
                "function": {"name": "system_snapshot", "arguments": "{}"},
                "extra_content": signature,
            },
            {"id": "b", "type": "function", "function": {"name": "x", "arguments": "{}"}},
        ],
    }
    backend, _ = backend_returning(message)
    first, second = backend.complete([]).tool_calls
    assert first.extra == {"extra_content": signature}
    assert second.extra == {}


def test_temperature_is_omitted_when_none():
    backend, sent = backend_returning({"role": "assistant", "content": "hi"})
    backend.complete([])
    assert sent["temperature"] == 0.0

    backend, sent = backend_returning({"role": "assistant", "content": "hi"}, temperature=None)
    backend.complete([])
    assert "temperature" not in sent


def test_requests_are_spaced_by_min_interval(monkeypatch):
    clock = [100.0]
    sleeps = []

    def sleep(seconds):
        sleeps.append(seconds)
        clock[0] += seconds

    monkeypatch.setattr(openai_compat.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(openai_compat.time, "sleep", sleep)
    backend, _ = backend_returning({"role": "assistant", "content": "hi"}, min_interval_s=6.0)

    backend.complete([])  # the first request never waits
    clock[0] += 2.0
    backend.complete([])  # 2 s after the first: waits the other 4 s
    clock[0] += 10.0
    backend.complete([])  # 10 s after the second: no wait
    assert sleeps == [4.0]


def test_client_retries_are_configurable():
    backend, _ = backend_returning({"role": "assistant", "content": "hi"}, max_retries=6)
    assert backend.client.max_retries == 6
