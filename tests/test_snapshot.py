import shlex

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from faultline.executors import ExecResult
from faultline.safety.allowlist import validate
from faultline.tools.snapshot import (
    MAX_SECTION_LINES,
    MAX_UNIT_LOGS,
    SECTIONS,
    SystemSnapshot,
    problem_units,
    unit_log_argv,
)


class ScriptedExecutor:
    """Returns a result chosen by the program name; records every argv."""

    def __init__(self, results: dict[str, ExecResult]):
        self.results = results
        self.commands: list[list[str]] = []

    def run(self, argv, timeout):
        self.commands.append(argv)
        return self.results.get(argv[0], ExecResult("ok", "", 0))


@pytest.mark.parametrize(("title", "argv"), SECTIONS)
def test_every_snapshot_command_is_on_the_allowlist(title, argv):
    assert validate(shlex.join(argv)) == argv


def test_snapshot_runs_every_section_in_order():
    executor = ScriptedExecutor({})
    out = SystemSnapshot().run({}, executor)
    assert executor.commands == [argv for _, argv in SECTIONS]
    for title, argv in SECTIONS:
        assert f"## {title} ({shlex.join(argv)})" in out


def test_empty_output_reads_as_none():
    out = SystemSnapshot().run({}, ScriptedExecutor({"systemctl": ExecResult("", "", 0)}))
    assert "## Failed or restarting units" in out
    failed = out.split("## Failed or restarting units", 1)[1].split("##", 1)[0]
    assert "(none)" in failed


def test_a_failing_section_does_not_stop_the_others():
    results = {"ss": ExecResult("", "ss: permission denied", 1)}
    executor = ScriptedExecutor(results)
    out = SystemSnapshot().run({}, executor)
    assert "ss: permission denied" in out and "[exit code 1]" in out
    assert len(executor.commands) == len(SECTIONS)


def test_long_sections_are_capped():
    long = "\n".join(f"line {n}" for n in range(100))
    out = SystemSnapshot().run({}, ScriptedExecutor({"df": ExecResult(long, "", 0)}))
    assert f"line {MAX_SECTION_LINES - 1}" in out
    assert f"line {MAX_SECTION_LINES}\n" not in out
    assert f"[... {100 - MAX_SECTION_LINES} more lines; run the command alone]" in out


RESTARTING = "webapp.service loaded activating auto-restart Demo web application\n"
CRASH_LOG = "webapp[42]: OverflowError: bind(): port must be 0-65535.\n"


class UnitExecutor(ScriptedExecutor):
    """Lists the given units as failed or restarting; journalctl returns ``log``."""

    def __init__(self, listing: str, log: str = CRASH_LOG):
        super().__init__({"journalctl": ExecResult(log, "", 0)})
        self.listing = listing

    def run(self, argv, timeout):
        if argv[:2] == ["systemctl", "list-units"]:
            self.commands.append(argv)
            return ExecResult(self.listing, "", 0)
        return super().run(argv, timeout)


def test_restarting_units_are_listed_with_their_latest_logs():
    executor = UnitExecutor(RESTARTING)
    out = SystemSnapshot().run({}, executor)

    assert unit_log_argv("webapp.service") in executor.commands
    units = out.index("## Failed or restarting units")
    logs = out.index("## Latest log lines of webapp.service")
    memory = out.index("## Memory")
    assert units < logs < memory  # the logs follow the unit list
    assert "OverflowError" in out[logs:memory]


def test_no_problem_units_means_no_log_sections():
    executor = UnitExecutor("")
    out = SystemSnapshot().run({}, executor)
    assert "Latest log lines" not in out
    assert len(executor.commands) == len(SECTIONS)


def test_unit_logs_are_capped():
    names = [f"s{n}.service" for n in range(MAX_UNIT_LOGS + 2)]
    listing = "".join(f"{name} loaded failed failed x\n" for name in names)
    out = SystemSnapshot().run({}, UnitExecutor(listing))
    assert out.count("## Latest log lines of") == MAX_UNIT_LOGS
    assert f"[Logs not shown for {names[-2]}, {names[-1]}; use search_logs with unit.]" in out


def test_problem_units_parsing():
    listing = (
        "● nginx.service loaded failed failed The nginx HTTP server\n"
        "webapp.service loaded activating auto-restart Demo\n"
        "webapp.service loaded activating auto-restart Demo\n"
        "dev-sda1\\x2d.mount loaded failed failed Mount\n"
        "\n"
        "--output=json loaded failed failed not a unit\n"
        "0 loaded units listed.\n"
    )
    assert problem_units(listing) == ["nginx.service", "webapp.service"]


@pytest.mark.parametrize("unit", ["webapp.service", "getty@tty1.service", "a-b_c:d.e.socket"])
def test_unit_log_commands_are_on_the_allowlist(unit):
    argv = unit_log_argv(unit)
    assert validate(shlex.join(argv)) == argv


@settings(max_examples=500)
@given(st.text())
def test_any_listing_gives_only_allowed_log_commands(listing):
    for unit in problem_units(listing):
        argv = unit_log_argv(unit)
        assert validate(shlex.join(argv)) == argv
        assert argv[3] == f"--unit={unit}" and not unit.startswith("-")
