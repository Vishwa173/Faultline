import json

from typer.testing import CliRunner

from faultline import cli
from faultline.backends import ModelResponse, ToolCall, Usage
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
