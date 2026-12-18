import json

from typer.testing import CliRunner

from faultline import cli
from faultline.backends import ModelResponse, ToolCall, Usage
from faultline.backends.gemini import GEMINI_DEFAULT_MODEL, GEMINI_URL
from faultline.executors import ExecutorError
from faultline.executors.podman import StartupTiming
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


def test_container_and_image_are_exclusive():
    result = CliRunner().invoke(
        cli.app, ["diagnose", "x", "--container", "a", "--image", "b", "--no-trace"]
    )
    assert result.exit_code == 1
    assert "not both" in result.stderr


class FakeSandbox:
    instances: list["FakeSandbox"] = []

    def __init__(self, spec, keep=False):
        self.spec, self.keep, self.name = spec, keep, "fl-fake"
        self.timing = StartupTiming(created_s=0.1, booted_s=0.3, polls=2, state="running")
        self.removed = False
        FakeSandbox.instances.append(self)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.removed = True


class FakePodman:
    def __init__(self, container, user=None):
        self.container, self.user = container, user

    def check(self):
        pass


def test_image_starts_a_sandbox_and_removes_it_after_the_run(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "OpenAICompatBackend", OneAnswerBackend)
    monkeypatch.setattr(cli, "Sandbox", FakeSandbox)
    monkeypatch.setattr(cli, "PodmanExecutor", FakePodman)
    result = CliRunner().invoke(
        cli.app, ["diagnose", "x", "--image", "img", "--quiet", "--trace-dir", str(tmp_path)]
    )
    assert result.exit_code == 0
    (box,) = FakeSandbox.instances
    assert (box.spec.image, box.keep, box.removed) == ("img", False, True)
    (trace,) = tmp_path.glob("*.jsonl")
    events = read_trace(trace)
    sandbox = next(e for e in events if e["event"] == "sandbox")
    assert (sandbox["container"], sandbox["state"], sandbox["booted_s"]) == (
        "fl-fake",
        "running",
        0.3,
    )
    start = next(e for e in events if e["event"] == "run_start")
    assert start["executor"] == "FakePodman"


class BrokenSandbox(FakeSandbox):
    def __enter__(self):
        raise ExecutorError("cannot start a container from 'img': image not known")


def test_a_failed_sandbox_start_leaves_no_empty_trace(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "OpenAICompatBackend", OneAnswerBackend)
    monkeypatch.setattr(cli, "Sandbox", BrokenSandbox)
    result = CliRunner().invoke(
        cli.app, ["diagnose", "x", "--image", "img", "--trace-dir", str(tmp_path)]
    )
    assert result.exit_code == 1
    assert "image not known" in result.stderr
    assert list(tmp_path.glob("*.jsonl")) == []
