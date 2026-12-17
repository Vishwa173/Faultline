import shlex

import pytest

from faultline.executors import ExecResult
from faultline.safety.allowlist import validate
from faultline.tools.snapshot import MAX_SECTION_LINES, SECTIONS, SystemSnapshot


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
    assert "## Failed units" in out
    failed = out.split("## Failed units", 1)[1].split("##", 1)[0]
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
