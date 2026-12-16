import os
import time

import pytest

from faultline.executors import ExecResult
from faultline.executors.local import LocalExecutor
from faultline.safety import paths
from faultline.safety.limits import truncate
from faultline.safety.paths import PathDenied, check_readable
from faultline.tools import ToolError
from faultline.tools.read_file import ReadFile
from faultline.tools.run_command import RunCommand

# --- limits ---------------------------------------------------------------------------------


def test_truncate_keeps_head_and_tail():
    text = "A" * 100 + "B" * 1000 + "C" * 100
    out = truncate(text, limit=300)
    assert out.startswith("A" * 100)
    assert out.endswith("C" * 100)
    assert "omitted" in out
    assert truncate("short", limit=300) == "short"


# --- local executor -------------------------------------------------------------------------


def test_executor_runs_without_a_shell():
    result = LocalExecutor().run(["echo", "$HOME;", "id"], timeout=5)
    assert result.stdout == "$HOME; id\n"


def test_executor_timeout_kills_the_process_group():
    # The grandchild keeps the output pipe open. Killing only the direct child would leave
    # communicate() waiting for the grandchild's full 30 seconds.
    start = time.monotonic()
    result = LocalExecutor().run(["sh", "-c", "sleep 30 & sleep 30"], timeout=0.5)
    assert result.timed_out
    assert time.monotonic() - start < 5


def test_executor_missing_program():
    assert LocalExecutor().run(["no-such-program-xyz"], timeout=5).returncode == 127


def test_executor_uses_fixed_environment(monkeypatch):
    monkeypatch.setenv("SECRET_TOKEN", "hunter2")
    result = LocalExecutor().run(["env"], timeout=5)
    assert "hunter2" not in result.stdout
    assert "SYSTEMD_PAGER=cat" in result.stdout


def test_executor_refuses_fifo(tmp_path):
    fifo = tmp_path / "pipe"
    os.mkfifo(fifo)
    with pytest.raises(OSError, match="not a regular file"):
        LocalExecutor().read_bytes(str(fifo), 100)


# --- run_command ----------------------------------------------------------------------------


class CannedExecutor:
    def __init__(self, result: ExecResult):
        self.result = result

    def run(self, argv, timeout):
        return self.result


@pytest.mark.parametrize(
    ("result", "expected"),
    [
        (ExecResult("ok\n", "", 0), "ok"),
        (ExecResult("", "", 0), "(no output, exit code 0)"),
        (ExecResult("out", "warn", 3), "out\n[stderr]\nwarn\n[exit code 3]"),
        (ExecResult("part", "", -9, timed_out=True), "part\n[timed out after 10s"),
    ],
)
def test_run_command_formats_output(result, expected):
    out = RunCommand().run({"command": "df -h", "reason": "r"}, CannedExecutor(result))
    assert out.startswith(expected)


@pytest.mark.parametrize(
    ("args", "message"),
    [
        ({"reason": "r"}, "invalid arguments: command: Field required"),
        ({"command": "   ", "reason": "r"}, "command: String should have at least 1 character"),
        ({"command": 5, "reason": "r"}, "command: Input should be a valid string"),
    ],
)
def test_run_command_validates_arguments(args, message):
    with pytest.raises(ToolError, match=message):
        RunCommand().run(args, CannedExecutor(ExecResult("", "", 0)))


def test_run_command_ignores_unknown_arguments_and_strips_whitespace():
    executor = CannedExecutor(ExecResult("ok", "", 0))
    args = {"command": "  df -h  ", "reason": "r", "verbose": True}
    assert RunCommand().run(args, executor) == "ok"


def test_run_command_real_executor():
    out = RunCommand().run({"command": "uname -s", "reason": "r"}, LocalExecutor())
    assert out == "Linux"


# --- path policy and read_file --------------------------------------------------------------


@pytest.mark.parametrize(
    "path", ["/etc/fstab", "/var/log/messages", "/proc/meminfo", "/home/alice/.config/x.conf"]
)
def test_paths_allowed(path):
    check_readable(path)


@pytest.mark.parametrize(
    "path",
    [
        "/root/.bashrc",
        "/home/alice/.bashrc",
        "/home/alice/.ssh/id_ed25519",
        "/etc/shadow",
        "/etc/gshadow-",
        "/etc/ssh/ssh_host_ed25519_key",
        "/etc/pki/tls/private/server.key",
        "/opt/app/.env",
        "/proc/1/environ",
        "/proc/kmsg",
        "/etcetera/passwd",
        "relative/path",
    ],
)
def test_paths_denied(path):
    with pytest.raises(PathDenied):
        check_readable(path)


@pytest.fixture
def root(tmp_path, monkeypatch):
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    monkeypatch.setattr(paths, "ALLOWED_ROOTS", [str(allowed)])
    return allowed


def read(args):
    return ReadFile().run(args, LocalExecutor())


def test_read_file_numbers_lines(root):
    f = root / "app.conf"
    f.write_text("".join(f"line {i}\n" for i in range(1, 21)))
    out = read({"path": str(f), "start_line": 9, "max_lines": 3})
    assert out.splitlines() == [
        f"{f}: lines 9-11 of 20",
        " 9| line 9",
        "10| line 10",
        "11| line 11",
    ]


def test_read_file_resolves_traversal_and_symlinks(root, tmp_path):
    secret = tmp_path / "outside.txt"
    secret.write_text("secret")
    (root / "link").symlink_to(secret)
    with pytest.raises(PathDenied):
        read({"path": str(root / "link")})
    with pytest.raises(PathDenied):
        read({"path": f"{root}/../outside.txt"})


def test_read_file_errors(root):
    (root / "bin").write_bytes(b"\x7fELF\0\0")
    (root / "empty").write_text("")
    (root / "two").write_text("a\nb\n")
    with pytest.raises(ToolError, match="binary"):
        read({"path": str(root / "bin")})
    with pytest.raises(ToolError, match="no such file"):
        read({"path": str(root / "missing")})
    with pytest.raises(ToolError, match="past the end"):
        read({"path": str(root / "two"), "start_line": 5})
    with pytest.raises(ToolError, match="max_lines: Input should be less than or equal to 500"):
        read({"path": str(root / "two"), "max_lines": 10_000})
    assert "empty file" in read({"path": str(root / "empty")})


def test_read_file_accepts_numeric_strings(root):
    (root / "f").write_text("a\nb\nc\n")
    assert read({"path": str(root / "f"), "start_line": "2", "max_lines": "1"}).endswith("2| b")
