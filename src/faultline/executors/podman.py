"""Executor that runs commands and reads files inside a running Podman container."""

from faultline.executors import ExecResult, ExecutorError
from faultline.executors.local import SAFE_ENV, LocalExecutor

# Extra seconds the host waits beyond the in-container timeout before killing the client.
_CLIENT_GRACE_S = 5.0


class PodmanExecutor:
    def __init__(self, container: str, user: str | None = None, podman: str = "podman"):
        self.container = container
        # None runs as the container's default user (usually root). An unprivileged user is
        # preferred: least privilege holds even if a command slips past the allowlist.
        self.user = user
        self.podman = podman
        self._host = LocalExecutor()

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
