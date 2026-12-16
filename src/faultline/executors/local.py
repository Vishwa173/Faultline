"""Executor that runs commands and reads files on the local host."""

import os
import signal
import stat
import subprocess

from faultline.executors import ExecResult

# A fixed, minimal environment: a trusted PATH, stable untranslated output, and no pagers or
# colour codes. A pager such as less can itself run commands, so it must never start.
SAFE_ENV = {
    "PATH": "/usr/local/bin:/usr/bin:/usr/local/sbin:/usr/sbin",
    "LANG": "C.UTF-8",
    "LC_ALL": "C.UTF-8",
    "TERM": "dumb",
    "PAGER": "cat",
    "SYSTEMD_PAGER": "cat",
    "SYSTEMD_COLORS": "0",
}


class LocalExecutor:
    def run(self, argv: list[str], timeout: float) -> ExecResult:
        try:
            # A new session makes the child a process-group leader, so a timeout can kill the
            # child together with anything it spawned.
            proc = subprocess.Popen(
                argv,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=SAFE_ENV,
                start_new_session=True,
            )
        except FileNotFoundError:
            return ExecResult("", f"{argv[0]}: command not found", 127)
        except PermissionError as e:
            return ExecResult("", f"{argv[0]}: {e.strerror}", 126)

        try:
            out, err = proc.communicate(timeout=timeout)
            timed_out = False
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            out, err = proc.communicate()
            timed_out = True

        return ExecResult(
            stdout=out.decode("utf-8", errors="replace"),
            stderr=err.decode("utf-8", errors="replace"),
            returncode=proc.returncode,
            timed_out=timed_out,
        )

    def realpath(self, path: str) -> str:
        return os.path.realpath(path)

    def read_bytes(self, path: str, max_bytes: int) -> bytes:
        # O_NONBLOCK keeps open() from hanging on a FIFO; the type check then rejects it.
        fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
        try:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                raise OSError(f"{path} is not a regular file")
            os.set_blocking(fd, True)
            with os.fdopen(fd, "rb", closefd=False) as f:
                return f.read(max_bytes)
        finally:
            os.close(fd)
