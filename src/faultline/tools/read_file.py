from pydantic import Field

from faultline.executors import Executor
from faultline.safety.limits import truncate
from faultline.safety.paths import ALLOWED_ROOTS, check_readable
from faultline.tools import Tool, ToolArgs, ToolError

MAX_FILE_BYTES = 2 * 1024 * 1024
DEFAULT_LINES = 200
MAX_LINES = 500


class ReadFileArgs(ToolArgs):
    path: str = Field(min_length=1, description="Absolute path, e.g. '/etc/fstab'.")
    start_line: int = Field(1, ge=1, description="First line to return, counting from 1.")
    max_lines: int = Field(
        DEFAULT_LINES, ge=1, le=MAX_LINES, description=f"Lines to return, at most {MAX_LINES}."
    )


class ReadFile(Tool[ReadFileArgs]):
    name = "read_file"
    description = (
        "Read a text file and return it with line numbers, so evidence can cite path:line. "
        "Use it for configuration (unit files, /etc/fstab, /etc/resolv.conf), log files under "
        "/var/log and kernel state under /proc and /sys. "
        f"Readable directories: {', '.join(ALLOWED_ROOTS)}. Files that may hold secrets "
        f"(private keys, /etc/shadow, .env) are refused. Returns at most {MAX_LINES} lines per "
        "call; use start_line to page through longer files."
    )
    Args = ReadFileArgs

    def execute(self, args: ReadFileArgs, executor: Executor) -> str:
        path, start, count = args.path, args.start_line, args.max_lines

        resolved = executor.realpath(path)
        check_readable(resolved)
        try:
            data = executor.read_bytes(resolved, MAX_FILE_BYTES + 1)
        except FileNotFoundError:
            raise ToolError(f"{path}: no such file") from None
        except OSError as e:
            raise ToolError(f"{path}: {e.strerror or e}") from None

        if b"\0" in data[:8192]:
            raise ToolError(f"{path} is a binary file")
        partial = len(data) > MAX_FILE_BYTES
        lines = data[:MAX_FILE_BYTES].decode("utf-8", errors="replace").splitlines()
        if not lines:
            return f"{resolved}: (empty file)"
        if start > len(lines):
            raise ToolError(f"start_line {start} is past the end of the file ({len(lines)} lines)")

        end = min(start + count - 1, len(lines))
        width = len(str(end))
        body = "\n".join(f"{n:>{width}}| {lines[n - 1]}" for n in range(start, end + 1))
        total = f"{len(lines)}+ (first 2 MB only)" if partial else str(len(lines))
        shown = resolved if resolved == path else f"{path} -> {resolved}"
        return truncate(f"{shown}: lines {start}-{end} of {total}\n{body}")
