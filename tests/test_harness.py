"""Harness and fix verification, with the sandbox and the model faked."""

import json
from contextlib import contextmanager
from pathlib import Path

import pytest

from faultline.backends import ModelResponse, ToolCall, Usage
from faultline.bench import harness
from faultline.bench.gen import generate
from faultline.bench.graders import invariants
from faultline.bench.graders.fixcheck import verify_fix
from faultline.executors import ExecResult, ExecutorError
from faultline.schema import Diagnosis

OK = ExecResult("", "", 0)


class FakeBox:
    """A sandbox whose scripts and commands succeed unless told otherwise."""

    def __init__(self, inst, healthy_after_fix=True, inject_ok=True, needs_restart=False):
        self.inst = inst
        self.needs_restart = needs_restart
        self.restarted = False
        self.name = "fl-fake"
        self.healthy_after_fix = healthy_after_fix
        self.inject_ok = inject_ok
        self.ran: list[tuple[str | None, list[str]]] = []
        self.fixed = False

    def executor(self, user="faultline"):
        box = self

        class Ex:
            def run(self, argv, timeout):
                box.ran.append((user, argv))
                if argv[:2] == ["bash", "-c"]:
                    script = argv[2]
                    if script == box.inst.inject:
                        return OK if box.inject_ok else ExecResult("", "inject broke\n", 1)
                    if script == box.inst.healthcheck:
                        healthy = box.fixed and box.healthy_after_fix
                        healthy = healthy and (box.restarted or not box.needs_restart)
                        return OK if healthy else ExecResult("UNHEALTHY: x\n", "", 1)
                    if "reset-failed" in script:  # the harness's diagnostic restart
                        box.restarted = True
                        return OK
                    box.fixed = True  # a fix command
                    return OK
                if argv[0] == "systemctl":
                    return ExecResult("webapp.service loaded active running x\n", "", 0)
                if argv[0] == "sha256sum":
                    return ExecResult("".join(f"abc  {p}\n" for p in argv[2:]), "", 0)
                if argv[0] == "stat":
                    return ExecResult("", "No such file\n", 1)
                return OK

            def realpath(self, path):
                return path

            def read_bytes(self, path, max_bytes):
                return b""

        return Ex()


def answer_for(inst, fix=True, correct=True) -> dict:
    gt = inst.ground_truth
    cause = gt.root_cause if correct else "Something unrelated is wrong."
    return {
        "root_cause": cause[:1000],
        "category": inst.category,
        "evidence": [{"source": "systemctl status", "quote": "Active: failed"}],
        "fix": [{"command": "systemctl restart x", "explanation": "restart"}] if fix else [],
        "verify": "systemctl is-active x",
        "confidence": "high",
    }


class SubmitBackend:
    """Submits a fixed answer on its first call."""

    model = "fake-model"

    def __init__(self, inst_for_seed, **answer_kwargs):
        self.inst_for_seed = inst_for_seed
        self.answer_kwargs = answer_kwargs

    def complete(self, messages, tools=None):
        report = messages[1]["content"]
        inst = self.inst_for_seed(report)
        raw = json.dumps(answer_for(inst, **self.answer_kwargs))
        call = ToolCall("s1", "submit_diagnosis", raw, json.loads(raw))
        return ModelResponse(content=None, tool_calls=[call], usage=Usage(100, 20))


CFG = harness.BenchConfig(
    name="unit", templates=["svc-execstart-typo", "perm-data-dir-owner"], seeds="0-1", parallel=2
)
INSTANCES = harness.instances(CFG)


def by_report(report: str):
    return next(i for i in INSTANCES if i.user_report in report)


def run(tmp_path: Path, box_kwargs=None, limit=None, **answer_kwargs):
    boxes: list[FakeBox] = []

    @contextmanager
    def sandbox(inst):
        box = FakeBox(inst, **(box_kwargs or {}))
        boxes.append(box)
        yield box

    lines: list[str] = []
    results, errors = harness.run_bench(
        CFG,
        tmp_path,
        backend=lambda cfg: SubmitBackend(by_report, **answer_kwargs),
        sandbox=sandbox,
        progress=lines.append,
        limit=limit,
    )
    return results, errors, boxes, lines


def test_every_trial_is_run_graded_and_recorded(tmp_path):
    results, errors, boxes, _ = run(tmp_path)
    assert errors == [] and len(results) == len(INSTANCES) == 4
    for r in results:
        assert r.rules.passed and r.fix.verified
        assert (r.provider, r.model, r.prompt, r.config) == ("ollama", "fake-model", "system_v3",
                                                             "unit")  # fmt: skip
        assert (tmp_path / r.template_id / r.trace).exists()
        assert r.instance_digest == generate(r.template_id, r.seed).digest
    for box in boxes:
        users = {user for user, argv in box.ran if argv[:2] == ["bash", "-c"]}
        assert users == {None}, "scenario scripts and fixes run as root"


def test_results_resume_instead_of_rerunning(tmp_path):
    _, _, _, lines = run(tmp_path, limit=1)
    assert "0 already done, running 1" in lines[0], "--limit does not count as done"
    results, _, boxes, lines = run(tmp_path)
    assert len(results) == 4 and len(boxes) == 3
    assert "1 already done, running 3" in lines[0]


def _make_stale(tmp_path, inst):
    path = harness.result_path(tmp_path, inst, 0)
    r = harness.TrialResult.model_validate_json(path.read_text())
    path.write_text(r.model_copy(update={"instance_digest": "0" * 64}).model_dump_json())


def test_stale_results_are_archived_and_rerun(tmp_path):
    run(tmp_path)
    stale = INSTANCES[1]
    _make_stale(tmp_path, stale)
    results, _, boxes, lines = run(tmp_path)
    assert len(boxes) == 1 and boxes[0].inst == stale
    assert "3 already done, running 1 (1 stale)" in lines[0]
    assert all(r.instance_digest == generate(r.template_id, r.seed).digest for r in results)
    archived = tmp_path / "stale" / stale.template_id / f"{stale.seed}-0-000000000000.json"
    assert archived.exists() and archived.with_suffix(".jsonl").exists()
    # The archive is not read as results.
    assert len(harness.load_results(tmp_path)) == 4


def test_limit_leaves_stale_results_it_does_not_rerun(tmp_path):
    run(tmp_path)
    for inst in INSTANCES[:2]:
        _make_stale(tmp_path, inst)
    _, _, boxes, _ = run(tmp_path, limit=1)
    assert len(boxes) == 1
    assert harness.result_path(tmp_path, INSTANCES[1], 0).exists(), "not archived: not rerun"


def test_a_wrong_answer_is_a_result_not_a_retry(tmp_path):
    results, errors, _, _ = run(tmp_path, correct=False)
    assert errors == [] and len(results) == 4
    assert not any(r.rules.passed for r in results)
    # The fix still gets verified on its own merits.
    assert all(r.fix.verified for r in results)


def test_an_unfixed_system_is_not_verified(tmp_path):
    results, _, _, _ = run(tmp_path, box_kwargs={"healthy_after_fix": False})
    assert all(r.fix.attempted and not r.fix.verified for r in results)
    assert all("UNHEALTHY" in r.fix.health_output for r in results)


def test_no_proposed_fix_is_not_attempted(tmp_path):
    results, _, _, _ = run(tmp_path, fix=False)
    assert all(not r.fix.attempted and not r.fix.verified for r in results)


def test_infrastructure_errors_leave_no_result_and_are_retried(tmp_path):
    results, errors, _, lines = run(tmp_path, box_kwargs={"inject_ok": False})
    assert results == [] and len(errors) == 4
    assert all("inject broke" in e for e in errors)
    assert list(tmp_path.glob("*/*.json")) == []
    results, errors, _, _ = run(tmp_path)
    assert len(results) == 4 and errors == []


def all_row(table: str) -> str:
    return next(line for line in table.splitlines() if line.startswith("ALL"))


def test_summary_table(tmp_path):
    results, _, _, _ = run(tmp_path)
    table = harness.summary(results)
    assert "svc-execstart-typo" in table and "ALL" in table
    assert "4/4" in all_row(table)
    headline = harness.headline(results)
    assert "root cause 100% [16, 100]" in headline and "2 templates, 4 trials" in headline


def test_instances_follow_the_split():
    cfg = harness.BenchConfig(name="x", seeds="0-2")
    found = harness.instances(cfg)
    assert {i.split for i in found} == {"train"}
    assert len(found) == 3 * len({i.template_id for i in found})
    with pytest.raises(Exception, match="train split, not test"):
        harness.instances(
            harness.BenchConfig(
                name="x", split="test", templates=["svc-user-missing"], seeds="20000"
            )
        )


def test_config_files_load_and_reject_unknown_keys(tmp_path):
    good = tmp_path / "c.yaml"
    good.write_text("name: dev-a\nseeds: 0-3\nparallel: 1\n")
    assert harness.load_config(good).seeds == "0-3"
    bad = tmp_path / "bad.yaml"
    bad.write_text("name: dev-a\ntemprature: 0\n")
    with pytest.raises(ValueError, match="temprature"):
        harness.load_config(bad)


def test_the_shipped_configs_are_valid():
    for path in Path("bench/configs").glob("*.yaml"):
        cfg = harness.load_config(path)
        assert harness.instances(cfg), path


def test_verify_fix_reports_each_command():
    inst = generate("svc-execstart-typo", 0)
    box = FakeBox(inst)
    root = box.executor(user=None)
    d = Diagnosis.model_validate(answer_for(inst))
    result = verify_fix(root, inst, d, invariants.snapshot(root, inst.invariants))
    assert result.verified and [c.command for c in result.commands] == ["systemctl restart x"]
    assert verify_fix(root, inst, None, invariants.Snapshot()).attempted is False


def test_sandbox_errors_are_infrastructure_errors(tmp_path):
    @contextmanager
    def broken(inst):
        raise ExecutorError("cannot start a container")
        yield

    _, errors = harness.run_bench(
        CFG, tmp_path, backend=lambda cfg: SubmitBackend(by_report), sandbox=broken,
        progress=lambda line: None,
    )  # fmt: skip
    assert len(errors) == 4 and "cannot start a container" in errors[0]


def test_a_right_fix_without_a_restart_is_not_verified_but_flagged(tmp_path):
    results, _, boxes, _ = run(tmp_path, box_kwargs={"needs_restart": True})
    assert all(not r.fix.verified and r.fix.healthy_after_restart for r in results)
    restarts = [argv[2] for box in boxes for _, argv in box.ran if "reset-failed" in argv[-1]]
    assert len(restarts) == 4 and all("systemctl restart" in r for r in restarts)
    assert "4/4" in all_row(harness.summary(results))


def test_a_wrong_fix_stays_unhealthy_after_the_restart(tmp_path):
    results, _, _, _ = run(tmp_path, box_kwargs={"healthy_after_fix": False})
    assert all(r.fix.healthy_after_restart is False for r in results)


def test_verified_fixes_skip_the_diagnostic_restart(tmp_path):
    results, _, boxes, _ = run(tmp_path)
    assert all(r.fix.healthy_after_restart is None for r in results)
    assert not any("reset-failed" in argv[-1] for box in boxes for _, argv in box.ran)


def test_dev_uses_train_templates_on_dev_seeds():
    cfg = harness.BenchConfig(name="x", split="dev", templates=["svc-user-missing"], seeds="10000")
    (inst,) = harness.instances(cfg)
    assert inst.split == "train"
    with pytest.raises(ValueError, match="not dev seeds"):
        harness.instances(harness.BenchConfig(name="x", split="dev", seeds="100"))


def test_train_configs_cannot_reach_dev_or_test_seeds():
    with pytest.raises(ValueError, match="seeds 10000 are not train seeds"):
        harness.instances(harness.BenchConfig(name="x", seeds="10000"))
    with pytest.raises(ValueError, match="not test seeds"):
        harness.instances(harness.BenchConfig(name="x", split="test", seeds="0"))


def test_collection_order_is_breadth_first():
    keys = [("b", 0, 0), ("a", 1, 0), ("a", 0, 1), ("a", 0, 0), ("b", 0, 1)]
    ordered = [keys[i] for i in harness.collection_order(keys)]
    assert ordered == [("a", 0, 0), ("b", 0, 0), ("a", 0, 1), ("b", 0, 1), ("a", 1, 0)]


def test_a_template_stops_after_enough_verified_fixes(tmp_path):
    cfg = CFG.model_copy(update={"trials": 3, "stop_template_after": 1, "parallel": 1})

    @contextmanager
    def sandbox(inst):
        yield FakeBox(inst)

    lines: list[str] = []
    results, errors = harness.run_bench(
        cfg, tmp_path, lambda _c: SubmitBackend(by_report), sandbox, lines.append
    )
    assert errors == []
    per_template = {t: sum(r.template_id == t for r in results) for t in cfg.templates}
    assert per_template == {t: 1 for t in cfg.templates}  # the rest were skipped
    assert sum("skipped" in line for line in lines) == len(INSTANCES) * 3 - len(cfg.templates)

    # A rerun counts the verified fixes already on disk and runs nothing.
    again, _ = harness.run_bench(
        cfg, tmp_path, lambda _c: SubmitBackend(by_report), sandbox, lines.append
    )
    assert len(again) == len(results)


def test_temperature_reaches_the_backend_and_the_result(tmp_path):
    from faultline.backends.factory import Provider, make_backend

    assert make_backend(Provider.ollama).temperature == 0.0
    assert make_backend(Provider.ollama, temperature=0.7).temperature == 0.7
    cfg = CFG.model_copy(update={"temperature": 0.7})

    @contextmanager
    def sandbox(inst):
        yield FakeBox(inst)

    r = harness.run_trial(cfg, INSTANCES[0], 0, tmp_path, lambda _c: SubmitBackend(by_report),
                          sandbox)  # fmt: skip
    assert r.temperature == 0.7
