"""Scenario self-test flow, with the sandbox faked; plus one opt-in run of every real template."""

import os
from contextlib import contextmanager

import pytest

from faultline.bench.gen import generate, list_templates
from faultline.bench.graders.fixcheck import restart_script
from faultline.bench.graders.invariants import Invariants
from faultline.bench.selftest import main, parse_seeds, selftest
from faultline.executors import ExecResult, ExecutorError

INST = generate("svc-execstart-typo", 0)
OK, FAIL = ExecResult("", "", 0), ExecResult("", "UNHEALTHY: billing-api.service is failed\n", 1)


class ScriptedSystem:
    """Returns a fixed result for each scenario script, and a healthy state for invariants."""

    def __init__(
        self, inject=OK, broken=FAIL, restarted=FAIL, fix=OK, healthy=OK, services_after=None
    ):
        self.results = {
            INST.inject: [inject],
            restart_script(INST.grading.restart_unit): [OK],
            INST.reference_fix: [fix],
            INST.healthcheck: [broken, restarted, healthy],
        }
        self.services_after = services_after
        self.fixed = False
        self.users: list[str | None] = []

    def executor(self, user="faultline"):
        self.users.append(user)
        return self

    def run(self, argv, timeout):
        if argv[:2] == ["bash", "-c"]:
            if argv[2] == INST.reference_fix:
                self.fixed = True
            return self.results[argv[2]].pop(0)
        if argv[0] == "systemctl":
            services = ["webapp.service"]
            if self.fixed and self.services_after is not None:
                services = self.services_after
            return ExecResult("".join(f"{s} loaded active running x\n" for s in services), "", 0)
        if argv[0] == "sha256sum":
            return ExecResult(f"abc  {argv[2]}\n", "", 0)
        if argv[0] == "find":
            return ExecResult("", "", 0)
        if argv[0] == "stat":
            return ExecResult("", "stat: No such file or directory\n", 1)
        raise AssertionError(argv)


def run_with(system):
    @contextmanager
    def factory(inst):
        yield system

    return selftest(INST, factory)


def test_a_good_scenario_passes_and_runs_its_scripts_as_root():
    system = ScriptedSystem()
    result = run_with(system)
    assert (result.ok, result.stage) == (True, "passed")
    assert system.users == [None]


@pytest.mark.parametrize(
    ("system", "stage", "detail"),
    [
        (ScriptedSystem(inject=ExecResult("", "useradd: oops\n", 1)), "inject failed",
         "useradd: oops"),
        (ScriptedSystem(broken=OK), "healthy after inject", "did not take effect"),
        (ScriptedSystem(restarted=OK), "healthy after restart", "undid the fault"),
        (ScriptedSystem(fix=ExecResult("", "sed: no such file\n", 4)), "reference fix failed",
         "sed: no such file"),
        (ScriptedSystem(healthy=FAIL), "unhealthy after fix", "UNHEALTHY"),
        (ScriptedSystem(services_after=[]), "invariants broken",
         "webapp.service was active before the fix"),
    ],
)  # fmt: skip
def test_each_failing_stage_is_reported(system, stage, detail):
    result = run_with(system)
    assert not result.ok
    assert result.stage == stage
    assert detail in result.detail


def test_missing_scripts_fail_without_a_sandbox():
    inst = INST.model_copy(update={"healthcheck": None})

    def no_sandbox(inst):
        raise AssertionError("a sandbox must not be started")

    assert selftest(inst, no_sandbox).stage == "missing scripts"


def test_a_sandbox_error_is_a_failure_not_a_crash():
    @contextmanager
    def broken(inst):
        raise ExecutorError("cannot start a container")
        yield

    result = selftest(INST, broken)
    assert (result.stage, result.detail) == ("sandbox error", "cannot start a container")


def test_parse_seeds():
    assert parse_seeds("0-3") == [0, 1, 2, 3]
    assert parse_seeds("1,5,9") == [1, 5, 9]
    assert parse_seeds("0-1,7") == [0, 1, 7]


def test_unknown_template_is_an_error(capsys):
    assert main(["nope"]) == 2
    assert "no template 'nope'" in capsys.readouterr().err


def test_instances_carry_their_invariants():
    assert isinstance(INST.invariants, Invariants)
    assert INST.invariants.unchanged == [f"{INST.params['app_dir']}/app.py"]


@pytest.mark.skipif(
    os.environ.get("FAULTLINE_PODMAN_TESTS") != "1",
    reason="set FAULTLINE_PODMAN_TESTS=1 to start real containers",
)
@pytest.mark.parametrize("template_id", list_templates())
def test_live_every_template_breaks_and_is_repaired(template_id):
    result = selftest(generate(template_id, 0))
    assert result.ok, f"{result.stage}: {result.detail}"
