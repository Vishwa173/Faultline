import json

from typer.testing import CliRunner

from faultline import cli
from faultline.backends import ModelResponse, ToolCall, Usage, factory
from faultline.backends.gemini import GEMINI_DEFAULT_MODEL, GEMINI_URL
from faultline.bench.gen import generate
from faultline.executors import ExecResult, ExecutorError
from faultline.executors.podman import StartupTiming
from faultline.tracing import read_trace

REPORT = {
    "root_cause": "test cause",
    "category": "systemd",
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
    monkeypatch.setattr(factory, "OpenAICompatBackend", OneAnswerBackend)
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
    monkeypatch.setattr(factory, "OpenAICompatBackend", RecordingBackend)
    result = CliRunner().invoke(cli.app, ["diagnose", "x", "--provider", "gemini", "--no-trace"])
    assert result.exit_code == 1
    assert "GEMINI_API_KEY" in result.stderr


def test_provider_settings(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    monkeypatch.setattr(factory, "OpenAICompatBackend", RecordingBackend)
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
    assert ollama["temperature"] == 0.0  # deterministic unless a config samples


def test_container_and_image_are_exclusive():
    result = CliRunner().invoke(
        cli.app, ["diagnose", "x", "--container", "a", "--image", "b", "--no-trace"]
    )
    assert result.exit_code == 1
    assert "only one of" in result.stderr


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

    inject_result = ExecResult("", "", 0)

    def executor(self, user="faultline"):
        self.scripts: list[tuple[str | None, list[str]]] = getattr(self, "scripts", [])
        box = self

        class Root:
            def run(self, argv, timeout):
                box.scripts.append((user, argv))
                return box.inject_result

        return Root()


class FakePodman:
    def __init__(self, container, user=None):
        self.container, self.user = container, user

    def check(self):
        pass


def test_image_starts_a_sandbox_and_removes_it_after_the_run(tmp_path, monkeypatch):
    monkeypatch.setattr(factory, "OpenAICompatBackend", OneAnswerBackend)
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
    monkeypatch.setattr(factory, "OpenAICompatBackend", OneAnswerBackend)
    monkeypatch.setattr(cli, "Sandbox", BrokenSandbox)
    result = CliRunner().invoke(
        cli.app, ["diagnose", "x", "--image", "img", "--trace-dir", str(tmp_path)]
    )
    assert result.exit_code == 1
    assert "image not known" in result.stderr
    assert list(tmp_path.glob("*.jsonl")) == []


class SymptomBackend(OneAnswerBackend):
    symptoms: list[str] = []

    def complete(self, messages, tools=None):
        SymptomBackend.symptoms.append(messages[-1]["content"])
        return super().complete(messages, tools)


def run_scenario(tmp_path, monkeypatch, *args, sandbox=FakeSandbox):
    monkeypatch.setattr(factory, "OpenAICompatBackend", SymptomBackend)
    monkeypatch.setattr(cli, "Sandbox", sandbox)
    monkeypatch.setattr(cli, "PodmanExecutor", FakePodman)
    FakeSandbox.instances, SymptomBackend.symptoms = [], []
    return CliRunner().invoke(
        cli.app,
        ["diagnose", "--scenario", "svc-execstart-typo", "--trace-dir", str(tmp_path), *args],
    )


def test_scenario_injects_as_root_and_uses_its_report(tmp_path, monkeypatch):
    inst = generate("svc-execstart-typo", 4)
    result = run_scenario(tmp_path, monkeypatch, "--seed", "4")
    assert result.exit_code == 0, result.output
    (box,) = FakeSandbox.instances
    assert box.scripts == [(None, ["bash", "-c", inst.inject])]
    assert box.removed
    assert inst.user_report in SymptomBackend.symptoms[0]
    # The ground truth is printed for the human after the run, never sent to the model.
    assert "Ground truth: svc-execstart-typo seed 4" in result.stderr
    assert inst.params["bad_path"] not in "".join(SymptomBackend.symptoms)
    (trace,) = tmp_path.glob("*.jsonl")
    event = next(e for e in read_trace(trace) if e["event"] == "scenario")
    assert (event["template_id"], event["seed"], event["split"], event["digest"]) == (
        "svc-execstart-typo",
        4,
        "train",
        inst.digest,
    )


class FailingInjectSandbox(FakeSandbox):
    inject_result = ExecResult("", "useradd: failure\n", 1)


def test_a_failed_injection_stops_before_the_agent(tmp_path, monkeypatch):
    result = run_scenario(tmp_path, monkeypatch, sandbox=FailingInjectSandbox)
    assert result.exit_code == 1
    assert "injecting svc-execstart-typo failed: useradd: failure" in result.stderr
    assert SymptomBackend.symptoms == []
    # The trace records the sandbox start, and that no agent run followed.
    (trace,) = tmp_path.glob("*.jsonl")
    assert not any(e["event"] == "run_start" for e in read_trace(trace))


def test_test_split_scenarios_need_allow_test(tmp_path, monkeypatch):
    held_out = generate("svc-execstart-typo", 0).model_copy(update={"split": "test"})
    monkeypatch.setattr(cli, "generate", lambda tid, seed: held_out)
    result = run_scenario(tmp_path, monkeypatch)
    assert result.exit_code == 1
    assert "test split" in result.stderr
    assert run_scenario(tmp_path, monkeypatch, "--allow-test", "-q").exit_code == 0


def test_unknown_scenario(tmp_path, monkeypatch):
    monkeypatch.setattr(factory, "OpenAICompatBackend", SymptomBackend)
    result = CliRunner().invoke(cli.app, ["diagnose", "--scenario", "nope", "--no-trace"])
    assert result.exit_code == 1
    assert "no template 'nope'" in result.stderr


def test_a_symptom_or_scenario_is_required():
    result = CliRunner().invoke(cli.app, ["diagnose", "--no-trace"])
    assert result.exit_code == 1
    assert "give --scenario" in result.stderr


def test_cleanup_asks_before_removing_and_removes_only_listed_sandboxes(monkeypatch):
    from faultline.executors import podman

    removed: list[list[str]] = []
    monkeypatch.setattr(podman, "leftover_sandboxes", lambda: ["fl-a1", "fl-b2"])
    monkeypatch.setattr(podman, "remove_sandboxes", lambda names: removed.append(names))
    declined = CliRunner().invoke(cli.app, ["cleanup"], input="n\n")
    assert declined.exit_code == 1 and removed == []
    assert "fl-a1, fl-b2" in declined.output
    accepted = CliRunner().invoke(cli.app, ["cleanup", "--yes"])
    assert accepted.exit_code == 0 and removed == [["fl-a1", "fl-b2"]]


def test_cleanup_with_nothing_left_over(monkeypatch):
    from faultline.executors import podman

    monkeypatch.setattr(podman, "leftover_sandboxes", list)
    result = CliRunner().invoke(cli.app, ["cleanup"])
    assert result.exit_code == 0 and "No sandboxes left over" in result.output
