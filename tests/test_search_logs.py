import pytest

from faultline.executors import ExecResult
from faultline.tools import ToolError
from faultline.tools.search_logs import SearchLogs, SearchLogsArgs, build_argv


class RecordingExecutor:
    def __init__(self, result: ExecResult | None = None):
        self.result = result or ExecResult("2026-12-16T10:00:00+0000 host app[1]: boom", "", 0)
        self.argv: list[str] | None = None

    def run(self, argv, timeout):
        self.argv = argv
        return self.result


def test_minimal_search():
    argv = build_argv(SearchLogsArgs(pattern="denied"))
    assert argv == [
        "journalctl",
        "--no-pager",
        "--quiet",
        "--output=short-iso",
        "--lines=50",
        "--grep=denied",
    ]


def test_every_filter_is_one_option_value_token():
    args = SearchLogsArgs(
        pattern="-f|--follow",
        unit="webapp.service",
        since="-1h",
        priority="err",
        max_lines=10,
    )
    argv = build_argv(args)
    # A pattern that looks like an option stays inside its --grep= token.
    assert "--grep=-f|--follow" in argv
    assert "-f" not in argv and "--follow" not in argv
    assert argv[-3:] == ["--unit=webapp.service", "--since=-1h", "--priority=err"]
    assert "--lines=10" in argv


@pytest.mark.parametrize(
    "changes",
    [
        {"pattern": ""},
        {"pattern": "a\x00b"},
        {"pattern": "line\nbreak"},
        {"unit": "web app"},
        {"unit": "-x"},
        {"unit": "a;b"},
        {"since": "$(date)"},
        {"since": "1h;rm"},
        {"priority": "loud"},
        {"max_lines": 0},
        {"max_lines": 201},
    ],
)
def test_invalid_arguments_are_rejected(changes):
    with pytest.raises(ToolError):
        SearchLogs().run({"pattern": "x"} | changes, RecordingExecutor())


def test_output_names_the_command_and_shows_matches():
    executor = RecordingExecutor()
    out = SearchLogs().run({"pattern": "boom", "unit": "app.service"}, executor)
    assert out.splitlines()[0].startswith("Command: journalctl ")
    assert "--unit=app.service" in out.splitlines()[0]
    assert "app[1]: boom" in out
    assert executor.argv is not None and executor.argv[0] == "journalctl"


def test_no_match_is_reported_plainly():
    executor = RecordingExecutor(ExecResult("", "", 1))
    out = SearchLogs().run({"pattern": "nothing"}, executor)
    assert out.endswith("No log entries match.")


def test_real_errors_are_still_shown():
    executor = RecordingExecutor(ExecResult("", "Failed to add filter: bad unit", 1))
    out = SearchLogs().run({"pattern": "x"}, executor)
    assert "[stderr]\nFailed to add filter" in out and "[exit code 1]" in out
