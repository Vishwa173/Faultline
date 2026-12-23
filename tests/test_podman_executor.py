"""PodmanExecutor tests with the host side faked, so they run without Podman."""

import os

import pytest

from faultline.executors import ExecResult, ExecutorError
from faultline.executors.local import LocalExecutor
from faultline.executors.podman import (
    SANDBOX_LABEL,
    PodmanExecutor,
    Sandbox,
    SandboxSpec,
    TmpfsVolume,
    leftover_sandboxes,
    remove_sandboxes,
)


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


# --- Sandbox --------------------------------------------------------------------------------

BUS_DOWN = ExecResult("", "Failed to connect to system scope bus via local transport", 1)


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


def sandbox(*results: ExecResult, **kwargs) -> tuple[Sandbox, FakeHost, FakeClock]:
    host, clock = FakeHost(*results), FakeClock()
    box = Sandbox(name="fl-test", host=host, clock=clock, sleep=clock.sleep, **kwargs)
    return box, host, clock


def test_sandbox_run_arguments_isolate_the_container():
    argv = SandboxSpec(image="img").run_args("fl-x")
    assert argv[:2] == ["run", "--detach"]
    assert argv[-1] == "img"
    for flag in (
        "--pull=never",
        "--systemd=always",
        "--network=none",
        "--memory=512m",
        "--memory-swap=512m",
        "--pids-limit=256",
        "--cpus=1",
        "--security-opt=no-new-privileges",
        f"{SANDBOX_LABEL}=1",
    ):
        assert flag in argv
    assert argv[argv.index("--name") + 1] == "fl-x"


def test_sandbox_waits_until_systemd_has_booted_then_removes_itself():
    box, host, _ = sandbox(
        ExecResult("0123abcd\n", "", 0),  # podman run
        BUS_DOWN,  # PID 1 has not opened its D-Bus socket yet
        ExecResult("running\n", "", 0),
        ExecResult("", "", 0),  # podman rm
    )
    with box as b:
        assert b.timing is not None
        assert b.timing.state == "running"
        assert b.timing.polls == 2
        assert b.executor().user == "faultline"
        assert b.executor(user=None).user is None
    argvs = [argv for argv, _ in host.calls]
    assert argvs[0][:2] == ["podman", "run"]
    assert argvs[1][-3:] == ["systemctl", "is-system-running", "--wait"]
    assert "--user" not in argvs[1]  # the boot check runs as root
    assert argvs[-1] == ["podman", "rm", "--force", "--time", "0", "fl-test"]


def test_degraded_counts_as_booted():
    box, _, _ = sandbox(ExecResult("id\n", "", 0), ExecResult("degraded\n", "", 1))
    assert box.start().state == "degraded"


def test_a_failed_run_raises_and_removes_nothing():
    box, host, _ = sandbox(ExecResult("", "Error: image not known", 125))
    with pytest.raises(ExecutorError, match="image not known"), box:
        pass
    assert len(host.calls) == 1


def test_a_boot_timeout_removes_the_container():
    results = [ExecResult("id\n", "", 0)] + [BUS_DOWN] * 1000 + [ExecResult("", "", 0)]
    box, host, _ = sandbox(*results, boot_timeout_s=1.0)
    with pytest.raises(ExecutorError, match="did not finish booting"):
        box.start()
    assert host.calls[-1][0][:3] == ["podman", "rm", "--force"]


def test_an_error_inside_the_block_still_removes_the_container():
    box, host, _ = sandbox(
        ExecResult("id\n", "", 0), ExecResult("running\n", "", 0), ExecResult("", "", 0)
    )
    with pytest.raises(RuntimeError), box:
        raise RuntimeError("agent crashed")
    assert host.calls[-1][0][:2] == ["podman", "rm"]


def test_keep_leaves_the_container_running():
    box, host, _ = sandbox(ExecResult("id\n", "", 0), ExecResult("running\n", "", 0), keep=True)
    with box:
        pass
    assert all(argv[1] != "rm" for argv, _ in host.calls)


TMPFS = (TmpfsVolume("/var/lib/x", "4m", inodes=64), TmpfsVolume("/srv/y", "1m"))


def test_tmpfs_volumes_are_created_mounted_and_removed_with_the_sandbox():
    ok = ExecResult("", "", 0)
    box, host, _ = sandbox(
        ok, ok, ExecResult("id\n", "", 0), ExecResult("running\n", "", 0), ok, ok,
        spec=SandboxSpec(tmpfs=TMPFS),
    )  # fmt: skip
    with box:
        pass
    argvs = [argv for argv, _ in host.calls]
    assert argvs[0][:3] == ["podman", "volume", "create"]
    assert "o=size=4m,nr_inodes=64" in argvs[0] and argvs[0][-1] == "fl-test-v0"
    assert f"{SANDBOX_LABEL}=1" in argvs[0]
    assert "o=size=1m" in argvs[1] and argvs[1][-1] == "fl-test-v1"
    assert (
        "--volume=fl-test-v0:/var/lib/x:Z" in argvs[2]
        and "--volume=fl-test-v1:/srv/y:Z" in argvs[2]
    )
    assert argvs[-2][:2] == ["podman", "rm"]
    assert argvs[-1] == ["podman", "volume", "rm", "--force", "fl-test-v0", "fl-test-v1"]


def test_a_noexec_tmpfs_is_a_plain_tmpfs_mount_not_a_volume():
    spec = SandboxSpec(tmpfs=(TmpfsVolume("/tmp", "64m", noexec=True), TMPFS[0]))
    argv = spec.run_args("fl-x")
    assert "--tmpfs=/tmp:rw,noexec,nosuid,nodev,size=64m" in argv
    assert "--volume=fl-x-v0:/var/lib/x:Z" in argv
    assert [args[-1] for args in spec.volume_create_args("fl-x")] == ["fl-x-v0"]
    with pytest.raises(ValueError, match="inode"):
        TmpfsVolume("/tmp", "1m", inodes=64, noexec=True)


def test_a_failed_volume_leaves_no_volumes_and_starts_no_container():
    box, host, _ = sandbox(
        ExecResult("", "", 0), ExecResult("", "Error: bad option", 125), ExecResult("", "", 0),
        spec=SandboxSpec(tmpfs=TMPFS),
    )  # fmt: skip
    with pytest.raises(ExecutorError, match="fl-test-v1.*bad option"):
        box.start()
    argvs = [argv for argv, _ in host.calls]
    assert argvs[-1] == ["podman", "volume", "rm", "--force", "fl-test-v0"]
    assert all(argv[1] != "run" for argv in argvs)


def test_a_failed_run_removes_its_volumes():
    box, host, _ = sandbox(
        ExecResult("", "", 0), ExecResult("", "Error: image not known", 125),
        ExecResult("", "", 0), spec=SandboxSpec(tmpfs=TMPFS[:1]),
    )  # fmt: skip
    with pytest.raises(ExecutorError, match="image not known"):
        box.start()
    assert host.calls[-1][0] == ["podman", "volume", "rm", "--force", "fl-test-v0"]


def test_failed_units_are_listed():
    listing = "webapp.service loaded failed failed Demo web application\n"
    box, _, _ = sandbox(ExecResult(listing, "", 0))
    assert box.failed_units() == ["webapp.service"]


def test_sandbox_names_are_unique():
    assert len({Sandbox().name for _ in range(100)}) == 100


# --- Live sandbox (opt-in: needs Podman and the image) --------------------------------------


@pytest.mark.skipif(
    os.environ.get("FAULTLINE_PODMAN_TESTS") != "1",
    reason="set FAULTLINE_PODMAN_TESTS=1 to start a real container",
)
def test_live_sandbox_boots_and_runs_commands_unprivileged():
    with Sandbox() as box:
        assert box.timing is not None and box.timing.state == "running"
        ex = box.executor()
        assert ex.run(["id", "-un"], 10).stdout.strip() == "faultline"
        assert ex.run(["systemctl", "is-active", "webapp"], 10).stdout.strip() == "active"
        # The sandbox has no route out: only the loopback interface exists.
        links = ex.run(["ip", "-brief", "link"], 10).stdout
        assert [line.split()[0] for line in links.splitlines()] == ["lo"]
        # setuid programs cannot raise privileges.
        status = ex.read_bytes("/proc/self/status", 10_000).decode()
        assert "NoNewPrivs:\t1" in status
        name = box.name
    gone = LocalExecutor().run(["podman", "container", "exists", name], 15)
    assert gone.returncode == 1


class RecordingHost:
    def __init__(self, listing: str = "", returncode: int = 0):
        self.listing, self.returncode = listing, returncode
        self.ran: list[list[str]] = []

    def run(self, argv, timeout):
        self.ran.append(argv)
        if argv[1] == "ps":
            return ExecResult(self.listing, "boom" if self.returncode else "", self.returncode)
        return ExecResult("", "", 0)


def test_leftover_sandboxes_are_found_by_their_label_only():
    host = RecordingHost("fl-b2\nfl-a1\n\n")
    assert leftover_sandboxes(host=host) == ["fl-a1", "fl-b2"]
    assert f"label={SANDBOX_LABEL}=1" in host.ran[0] and "--all" in host.ran[0]


def test_listing_failure_is_an_error():
    with pytest.raises(ExecutorError, match="cannot list sandboxes: boom"):
        leftover_sandboxes(host=RecordingHost(returncode=125))


def test_remove_sandboxes_forces_removal_and_skips_an_empty_list():
    host = RecordingHost()
    remove_sandboxes([], host=host)
    assert host.ran == []
    remove_sandboxes(["fl-a1", "fl-b2"], host=host)
    assert host.ran == [
        ["podman", "rm", "--force", "--time", "0", "fl-a1", "fl-b2"],
        ["podman", "volume", "prune", "--force", "--filter", f"label={SANDBOX_LABEL}=1"],
    ]
