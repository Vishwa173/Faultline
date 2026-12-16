from typer.testing import CliRunner

from faultline import cli
from faultline.backends import ModelResponse, Usage
from faultline.tracing import read_trace


class OneAnswerBackend:
    def __init__(self, model, **kwargs):
        self.model = model

    def complete(self, messages, tools=None):
        return ModelResponse(content="ROOT CAUSE: test", usage=Usage(5, 5))


def test_diagnose_prints_answer_and_writes_trace(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "OpenAICompatBackend", OneAnswerBackend)
    result = CliRunner().invoke(
        cli.app, ["diagnose", "disk full", "--quiet", "--trace-dir", str(tmp_path)]
    )
    assert result.exit_code == 0
    assert result.stdout.strip() == "ROOT CAUSE: test"
    (trace,) = tmp_path.glob("*.jsonl")
    assert read_trace(trace)[-1]["stop_reason"] == "final"
