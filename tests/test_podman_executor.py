"""PodmanExecutor tests with the host side faked, so they run without Podman."""

import pytest

from faultline.executors import ExecResult, ExecutorError
from faultline.executors.podman import PodmanExecutor


class FakeHost:
    def __init__(self, *results: ExecResult):
        self.results = list(results)
        self.calls: list[tuple[list[str], float]] = []

    def run(self, argv, timeout):
        self.calls.append((argv, timeout))
        return self.results.pop(0)


def executor(*results: ExecResult) -> tuple[PodmanExecutor, FakeHost]:
    ex = PodmanExecutor("box")
    ex._host = host = FakeHost(*results)
    return ex, host


def test_command_runs_in_the_container_under_timeout():
    ex, host = executor(ExecResult("active\n", "", 0))
    assert ex.run(["systemctl", "is-active", "webapp"], timeout=10).stdout == "active\n"
    argv, client_timeout = host.calls[0]
    assert argv[:2] == ["podman", "exec"]
    assert "SYSTEMD_PAGER=cat" in argv
    box = argv.index("box")
    assert argv[box + 1 :] == [
        "timeout",
        "--kill-after=1",
        "10",
        "systemctl",
        "is-active",
        "webapp",
    ]
    assert client_timeout > 10


@pytest.mark.parametrize("code", [124, 137])
def test_timeout_exit_codes_mark_the_result(code):
    ex, _ = executor(ExecResult("", "", code))
    assert ex.run(["sleep", "30"], timeout=1).timed_out


def test_missing_program():
    err = "timeout: failed to run command 'nope': No such file or directory\n"
    ex, _ = executor(ExecResult("", err, 127))
    assert ex.run(["nope"], 5) == ExecResult("", "nope: command not found", 127)


def test_read_bytes_checks_the_file_type_first():
    ex, host = executor(ExecResult("regular file\n", "", 0), ExecResult("a\nb\n", "", 0))
    assert ex.read_bytes("/etc/x", 100) == b"a\nb\n"
    assert host.calls[1][0][-4:] == ["--bytes", "100", "--", "/etc/x"]

    ex, _ = executor(ExecResult("fifo\n", "", 0))
    with pytest.raises(OSError, match="not a regular file"):
        ex.read_bytes("/var/log/pipe", 100)

    ex, _ = executor(ExecResult("", "stat: cannot stat", 1))
    with pytest.raises(FileNotFoundError):
        ex.read_bytes("/etc/missing", 100)


def test_realpath_resolves_in_the_container():
    ex, host = executor(ExecResult("/etc/shadow\n", "", 0))
    assert ex.realpath("/etc/../etc/shadow") == "/etc/shadow"
    assert host.calls[0][0][-4:] == [
        "realpath",
        "--canonicalize-missing",
        "--",
        "/etc/../etc/shadow",
    ]


def test_commands_run_as_the_configured_user():
    ex, host = executor(ExecResult("", "", 0))
    ex.user = "faultline"
    ex.run(["id"], 5)
    argv = host.calls[0][0]
    assert argv[argv.index("--user") + 1] == "faultline"
    assert argv.index("--user") < argv.index("box")


@pytest.mark.parametrize(
    ("results", "message"),
    [
        ([ExecResult("", "Error: no such container box", 125)], "cannot find container"),
        ([ExecResult("false\n", "", 0)], "is not running"),
        (
            [ExecResult("true\n", "", 0), ExecResult("", "unable to find user faultline", 126)],
            "cannot run commands as user 'faultline'",
        ),
    ],
)
def test_check_reports_unusable_targets(results, message):
    ex, _ = executor(*results)
    ex.user = "faultline"
    with pytest.raises(ExecutorError, match=message):
        ex.check()


def test_check_passes_for_a_running_container():
    ex, host = executor(ExecResult("true\n", "", 0), ExecResult("", "", 0))
    ex.check()
    assert host.calls[0][0][:3] == ["podman", "container", "inspect"]
