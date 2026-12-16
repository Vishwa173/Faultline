"""Executors decide where tools act: the local host, a container, or recorded logs.

The agent and its tools are identical in every setting; only the executor changes. That keeps
benchmark results representative of real use, and lets a model train on the exact interface it
runs with.
"""

from dataclasses import dataclass
from typing import Protocol


class ExecutorError(Exception):
    """The execution target is unusable (e.g. the container does not exist)."""


@dataclass
class ExecResult:
    stdout: str
    stderr: str
    returncode: int
    timed_out: bool = False


class Executor(Protocol):
    def run(self, argv: list[str], timeout: float) -> ExecResult:
        """Run a validated argv without a shell."""
        ...

    def realpath(self, path: str) -> str:
        """Resolve symlinks and ``..`` as the target system sees them."""
        ...

    def read_bytes(self, path: str, max_bytes: int) -> bytes:
        """Read at most ``max_bytes`` bytes of a file on the target system."""
        ...
