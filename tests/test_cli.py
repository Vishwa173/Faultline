import json

from typer.testing import CliRunner

from faultline import cli
from faultline.backends import ModelResponse, ToolCall, Usage
from faultline.backends.gemini import GEMINI_DEFAULT_MODEL, GEMINI_URL
from faultline.tracing import read_trace

REPORT = {
    "root_cause": "test cause",
    "evidence": [{"source": "systemctl status x", "quote": "Active: failed"}],
    "fix": [],
    "verify": "systemctl is-active x",
    "confidence": "low",
}


class OneAnswerBackend:
    def __init__(self, model, **kwargs):
        self.model = model

    def complete(self, messages, tools=None):
        raw = json.dumps(REPORT)
        submit = ToolCall("s1", "submit_diagnosis", raw, json.loads(raw))
        return ModelResponse(content=None, tool_calls=[submit], usage=Usage(5, 5))


def test_diagnose_prints_the_report_and_writes_trace(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "OpenAICompatBackend", OneAnswerBackend)
    result = CliRunner().invoke(
        cli.app, ["diagnose", "disk full", "--quiet", "--trace-dir", str(tmp_path)]
    )
    assert result.exit_code == 0
    assert result.stdout.startswith("**Root cause:** test cause")
    assert "**Confidence:** low" in result.stdout
    (trace,) = tmp_path.glob("*.jsonl")
    end = read_trace(trace)[-1]
    assert (end["stop_reason"], end["diagnosis"]["confidence"]) == ("submitted", "low")


class RecordingBackend(OneAnswerBackend):
    created: list[dict] = []

    def __init__(self, model, **kwargs):
        super().__init__(model)
        RecordingBackend.created.append({"model": model, **kwargs})


def test_gemini_provider_needs_a_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(cli, "OpenAICompatBackend", RecordingBackend)
    result = CliRunner().invoke(cli.app, ["diagnose", "x", "--provider", "gemini", "--no-trace"])
    assert result.exit_code == 1
    assert "GEMINI_API_KEY" in result.stderr


def test_provider_settings(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    monkeypatch.setattr(cli, "OpenAICompatBackend", RecordingBackend)
    RecordingBackend.created = []
    for args in (["--provider", "gemini"], ["--provider", "gemini", "--no-think"], []):
        result = CliRunner().invoke(cli.app, ["diagnose", "x", "-q", "--no-trace", *args])
        assert result.exit_code == 0, result.output

    gemini, gemini_low, ollama = RecordingBackend.created
    assert gemini["model"] == GEMINI_DEFAULT_MODEL and gemini["base_url"] == GEMINI_URL
    assert (gemini["api_key"], gemini["temperature"]) == ("k", None)
    assert gemini["reasoning_effort"] is None and gemini_low["reasoning_effort"] == "minimal"
    assert gemini["max_retries"] > 2
    assert (ollama["model"], ollama["reasoning_effort"]) == ("qwen3.5:4b", "none")
    assert "temperature" not in ollama  # the backend's deterministic default
