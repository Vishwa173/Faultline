"""Podman support: an executor for a running container, and disposable sandbox containers."""

import secrets
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Self

from faultline.executors import ExecResult, Executor, ExecutorError
from faultline.executors.local import SAFE_ENV, LocalExecutor

# Extra seconds the host waits beyond the in-container timeout before killing the client.
_CLIENT_GRACE_S = 5.0

DEFAULT_IMAGE = "localhost/faultline-fedora-systemd"
SANDBOX_LABEL = "faultline.sandbox"
# Final states of `systemctl is-system-running`; any other answer means boot is not finished.
_BOOTED_STATES = ("running", "degraded")
_READY_POLL_S = 0.05


class PodmanExecutor:
    def __init__(
        self,
        container: str,
        user: str | None = None,
        podman: str = "podman",
        host: Executor | None = None,
    ):
        self.container = container
        # None runs as the container's default user (usually root). An unprivileged user is
        # preferred: least privilege holds even if a command slips past the allowlist.
        self.user = user
        self.podman = podman
        # Runs the podman client itself; replaced by a fake in tests.
        self._host = host or LocalExecutor()

    def check(self) -> None:
        """Raise ``ExecutorError`` unless the container is running and the user can run commands."""
        state = self._host.run(
            [self.podman, "container", "inspect", "--format", "{{.State.Running}}", self.container],
            timeout=15,
        )
        if state.returncode != 0:
            detail = state.stderr.strip() or f"exit code {state.returncode}"
            raise ExecutorError(f"cannot find container {self.container!r}: {detail}")
        if state.stdout.strip() != "true":
            raise ExecutorError(f"container {self.container!r} is not running")
        probe = self._exec(["true"], timeout=10)
        if probe.returncode != 0:
            who = f"as user {self.user!r} " if self.user else ""
            detail = probe.stderr.strip() or f"exit code {probe.returncode}"
            raise ExecutorError(f"cannot run commands {who}in {self.container!r}: {detail}")

    def _exec(self, argv: list[str], timeout: float) -> ExecResult:
        env_flags = [
            flag for key, value in SAFE_ENV.items() for flag in ("--env", f"{key}={value}")
        ]
        # Killing the podman client on the host would leave the command running inside the
        # container, so the time limit is enforced in the container by timeout(1).
        # timeout(1) exits with 124 when the limit was hit, or 137 if KILL was needed.
        inner = ["timeout", "--kill-after=1", f"{timeout:g}", *argv]
        user_flags = ["--user", self.user] if self.user else []
        result = self._host.run(
            [self.podman, "exec", *user_flags, *env_flags, self.container, *inner],
            timeout=timeout + _CLIENT_GRACE_S,
        )
        if result.returncode in (124, 137):
            result.timed_out = True
        return result

    def run(self, argv: list[str], timeout: float) -> ExecResult:
        result = self._exec(argv, timeout)
        # A missing program is reported by timeout(1) with exit code 127.
        if result.returncode == 127 and "failed to run command" in result.stderr:
            return ExecResult("", f"{argv[0]}: command not found", 127)
        return result

    def realpath(self, path: str) -> str:
        result = self._exec(["realpath", "--canonicalize-missing", "--", path], timeout=5)
        if result.returncode != 0:
            raise OSError(result.stderr.strip() or f"cannot resolve {path}")
        return result.stdout.strip()

    def read_bytes(self, path: str, max_bytes: int) -> bytes:
        kind = self._exec(["stat", "--format=%F", "--", path], timeout=5)
        if kind.returncode != 0:
            raise FileNotFoundError(path)
        if kind.stdout.strip() not in ("regular file", "regular empty file"):
            raise OSError(f"{path} is not a regular file")
        result = self._exec(["head", "--bytes", str(max_bytes), "--", path], timeout=10)
        if result.returncode != 0:
            raise OSError(result.stderr.strip() or f"cannot read {path}")
        # The output was decoded with replacement characters; the bytes are re-encoded, so
        # binary content is detected by NUL bytes, which decoding preserves.
        return result.stdout.encode("utf-8")


@dataclass(frozen=True)
class TmpfsVolume:
    """A small tmpfs at ``path``: a filesystem of its own that a scenario can fill up.

    The sandbox cannot mount anything itself (no CAP_SYS_ADMIN), and ``podman run --tmpfs``
    accepts no inode limit, so each one is a Podman volume with tmpfs options, created with the
    sandbox and removed with it.
    """

    path: str
    size: str  # e.g. "4m"
    inodes: int | None = None
    # A noexec mount is a plain `podman run --tmpfs` instead: volumes silently drop noexec.
    # It cannot have an inode limit, which only volumes accept.
    noexec: bool = False

    def __post_init__(self) -> None:
        if self.noexec and self.inodes is not None:
            raise ValueError(f"{self.path}: a noexec tmpfs cannot have an inode limit")

    def options(self) -> str:
        opts = [f"size={self.size}"]
        if self.inodes is not None:
            opts.append(f"nr_inodes={self.inodes}")
        return ",".join(opts)


@dataclass(frozen=True)
class SandboxSpec:
    """How a sandbox container is created. The defaults isolate it from the host."""

    image: str = DEFAULT_IMAGE
    memory: str = "512m"
    pids_limit: int = 256
    cpus: float = 1.0
    # No network by default: the loopback interface still exists, so services can listen
    # and be checked, but nothing in the container can reach the host or the internet.
    network: str = "none"
    tmpfs: tuple[TmpfsVolume, ...] = ()
    extra_args: tuple[str, ...] = ()

    def _volumes(self) -> list[TmpfsVolume]:
        return [t for t in self.tmpfs if not t.noexec]

    def volume_names(self, name: str) -> list[str]:
        return [f"{name}-v{i}" for i in range(len(self._volumes()))]

    def volume_create_args(self, name: str) -> list[list[str]]:
        return [
            ["volume", "create", "--label", f"{SANDBOX_LABEL}=1", "--opt", "type=tmpfs",
             "--opt", "device=tmpfs", "--opt", f"o={vol.options()}", vol_name]
            for vol, vol_name in zip(self._volumes(), self.volume_names(name), strict=True)
        ]  # fmt: skip

    def run_args(self, name: str) -> list[str]:
        return [
            "run",
            "--detach",
            "--name",
            name,
            "--hostname",
            name,
            "--label",
            f"{SANDBOX_LABEL}=1",
            # Only a locally built image is used: a typo must fail, not fetch from a registry.
            "--pull=never",
            "--systemd=always",
            f"--network={self.network}",
            f"--memory={self.memory}",
            # Swap equal to memory means no swap: a memory limit set inside the container then
            # ends in an OOM kill, as on a server without swap, instead of swapping to the host.
            f"--memory-swap={self.memory}",
            f"--pids-limit={self.pids_limit}",
            f"--cpus={self.cpus:g}",
            # setuid programs (su, sudo) cannot raise privileges; systemd starts services as
            # their users by itself, so the image still boots normally.
            "--security-opt=no-new-privileges",
            # :Z gives each volume the container's private SELinux label; without it, root in
            # the container may write to the volume but not chown it.
            *(
                f"--volume={vol_name}:{vol.path}:Z"
                for vol, vol_name in zip(self._volumes(), self.volume_names(name), strict=True)
            ),
            *(
                f"--tmpfs={t.path}:rw,noexec,nosuid,nodev,size={t.size}"
                for t in self.tmpfs
                if t.noexec
            ),
            *self.extra_args,
            self.image,
        ]


@dataclass
class StartupTiming:
    """Seconds from the start of ``podman run`` until each milestone."""

    created_s: float
    booted_s: float
    polls: int
    state: str


@dataclass
class Sandbox:
    """A disposable systemd container: started on entry, booted, and removed on exit.

    The container itself is never trusted: commands run in it only through a
    ``PodmanExecutor``, as an unprivileged user unless the caller asks otherwise.
    """

    spec: SandboxSpec = field(default_factory=SandboxSpec)
    name: str = field(default_factory=lambda: f"fl-{secrets.token_hex(4)}")
    podman: str = "podman"
    host: Executor = field(default_factory=LocalExecutor)
    boot_timeout_s: float = 60.0
    keep: bool = False
    clock: Callable[[], float] = time.monotonic
    sleep: Callable[[float], None] = time.sleep
    timing: StartupTiming | None = None

    def __post_init__(self) -> None:
        self._root = PodmanExecutor(self.name, podman=self.podman, host=self.host)
        self._started = False
        self._volumes: list[str] = []

    def start(self) -> StartupTiming:
        """Create the container and wait until systemd has finished booting."""
        t0 = self.clock()
        self._create_volumes()
        created = self.host.run([self.podman, *self.spec.run_args(self.name)], timeout=60)
        if created.returncode != 0:
            self._remove_volumes()
            detail = created.stderr.strip() or f"exit code {created.returncode}"
            raise ExecutorError(f"cannot start a container from {self.spec.image!r}: {detail}")
        self._started = True
        created_s = self.clock() - t0
        try:
            state, polls = self._wait_for_boot(t0)
        except BaseException:
            self.remove()
            raise
        self.timing = StartupTiming(created_s, self.clock() - t0, polls, state)
        return self.timing

    def _create_volumes(self) -> None:
        for args in self.spec.volume_create_args(self.name):
            result = self.host.run([self.podman, *args], timeout=30)
            if result.returncode != 0:
                self._remove_volumes()
                detail = result.stderr.strip() or f"exit code {result.returncode}"
                raise ExecutorError(f"cannot create the sandbox volume {args[-1]!r}: {detail}")
            self._volumes.append(args[-1])

    def _remove_volumes(self) -> None:
        if self._volumes and not self.keep:
            self.host.run([self.podman, "volume", "rm", "--force", *self._volumes], timeout=60)
            self._volumes = []

    def _wait_for_boot(self, t0: float) -> tuple[str, int]:
        polls = 0
        while True:
            remaining = self.boot_timeout_s - (self.clock() - t0)
            if remaining <= 0:
                raise ExecutorError(
                    f"container {self.name!r} did not finish booting in {self.boot_timeout_s:g} s"
                )
            polls += 1
            # Until PID 1 opens its D-Bus socket, systemctl fails at once; after that, --wait
            # blocks until every start-up job has finished.
            result = self._root.run(
                ["systemctl", "is-system-running", "--wait"], timeout=max(1.0, remaining)
            )
            state = result.stdout.strip()
            if state in _BOOTED_STATES:
                return state, polls
            self.sleep(_READY_POLL_S)

    def failed_units(self) -> list[str]:
        """Names of failed units: the reason a booted container reports ``degraded``."""
        result = self._root.run(
            ["systemctl", "list-units", "--state=failed", "--plain", "--no-legend"], timeout=15
        )
        return [line.split()[0] for line in result.stdout.splitlines() if line.strip()]

    def executor(self, user: str | None = "faultline") -> PodmanExecutor:
        """An executor for the agent's commands; ``user=None`` runs them as root."""
        return PodmanExecutor(self.name, user=user, podman=self.podman, host=self.host)

    def remove(self) -> None:
        if not self._started or self.keep:
            return
        # The container is disposable, so it is killed at once instead of shut down cleanly.
        self.host.run([self.podman, "rm", "--force", "--time", "0", self.name], timeout=60)
        self._started = False
        self._remove_volumes()

    def __enter__(self) -> Self:
        self.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.remove()


def leftover_sandboxes(podman: str = "podman", host: Executor | None = None) -> list[str]:
    """Names of every sandbox container on this host, running or not.

    A sandbox is removed when its ``with`` block exits, but killing the process (Ctrl+C on a
    benchmark, ``kill``) skips that and leaves the container behind. Only containers carrying the
    sandbox label are listed, so containers made by hand are never touched.
    """
    host = host or LocalExecutor()
    result = host.run(
        [podman, "ps", "--all", "--filter", f"label={SANDBOX_LABEL}=1", "--format", "{{.Names}}"],
        timeout=30,
    )
    if result.returncode != 0:
        detail = result.stderr.strip() or f"exit code {result.returncode}"
        raise ExecutorError(f"cannot list sandboxes: {detail}")
    return sorted(line.strip() for line in result.stdout.splitlines() if line.strip())


def remove_sandboxes(
    names: list[str], podman: str = "podman", host: Executor | None = None
) -> None:
    """Remove the named containers at once, like :meth:`Sandbox.remove`."""
    if not names:
        return
    host = host or LocalExecutor()
    result = host.run([podman, "rm", "--force", "--time", "0", *names], timeout=120)
    if result.returncode != 0:
        detail = result.stderr.strip() or f"exit code {result.returncode}"
        raise ExecutorError(f"cannot remove sandboxes: {detail}")
    # Their tmpfs volumes are now unused; prune removes only volumes no container uses.
    host.run([podman, "volume", "prune", "--force", "--filter", f"label={SANDBOX_LABEL}=1"], 60)
