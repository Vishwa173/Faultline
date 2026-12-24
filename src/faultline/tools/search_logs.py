"""Search the systemd journal: the safe form of ``journalctl | grep``.

Models reach for pipes to filter logs, and pipes are never available. This tool exposes the
filters journalctl already has. It builds the argv itself, passing every value in the
``--option=value`` form, so a value can never be read as a separate option.
"""

import shlex
from typing import Literal

from pydantic import Field, ValidationError

from faultline.executors import Executor
from faultline.safety.limits import DEFAULT_TIMEOUT_S
from faultline.tools import Tool, ToolArgs, format_result

DEFAULT_LINES = 50
MAX_LINES = 200

# No control characters: they have no use in a search, and a NUL byte cannot be passed in argv.
_NO_CONTROL = r"^[^\x00-\x1f\x7f]+$"


class SearchLogsArgs(ToolArgs):
    pattern: str = Field(
        min_length=1,
        max_length=200,
        pattern=_NO_CONTROL,
        description=(
            "Regular expression to search for, e.g. 'denied|refused|No such file'. "
            "Case-insensitive unless it contains capital letters."
        ),
    )
    unit: str | None = Field(
        None,
        max_length=100,
        pattern=r"^[A-Za-z0-9][A-Za-z0-9@._:\\-]*$",
        description="Only this systemd unit, e.g. 'nginx.service'.",
    )
    since: str | None = Field(
        None,
        max_length=40,
        pattern=r"^[A-Za-z0-9 :+.-]+$",
        description="Only entries after this time, e.g. '-1h', 'today', '2026-12-16 10:00'.",
    )
    priority: (
        Literal["emerg", "alert", "crit", "err", "warning", "notice", "info", "debug"] | None
    ) = Field(None, description="Only entries at this priority or more severe, e.g. 'err'.")
    max_lines: int = Field(
        DEFAULT_LINES,
        ge=1,
        le=MAX_LINES,
        description=f"Most recent matching lines to return, at most {MAX_LINES}.",
    )


def build_argv(args: SearchLogsArgs) -> list[str]:
    argv = [
        "journalctl",
        "--no-pager",
        "--quiet",
        "--output=short-iso",
        f"--lines={args.max_lines}",
        f"--grep={args.pattern}",
    ]
    if args.unit:
        argv.append(f"--unit={args.unit}")
    if args.since:
        argv.append(f"--since={args.since}")
    if args.priority:
        argv.append(f"--priority={args.priority}")
    return argv


_FIXED = ["journalctl", "--no-pager", "--quiet", "--output=short-iso"]
_OPTIONS = {
    "--lines": "max_lines",
    "--grep": "pattern",
    "--unit": "unit",
    "--since": "since",
    "--priority": "priority",
}


def args_from_argv(argv: list[str]) -> SearchLogsArgs | None:
    """The arguments that build exactly ``argv``, or None if ``build_argv`` cannot produce it.

    The environment server uses it to recheck commands it receives: a search pattern may hold
    characters (such as "|") that the command allowlist refuses in a command line, but that are
    safe as the value of a single ``--grep=`` token.
    """
    if argv[: len(_FIXED)] != _FIXED:
        return None
    fields: dict[str, str] = {}
    for token in argv[len(_FIXED) :]:
        option, sep, value = token.partition("=")
        name = _OPTIONS.get(option)
        if not sep or name is None or name in fields:
            return None
        fields[name] = value
    try:
        args = SearchLogsArgs.model_validate(fields)
    except ValidationError:
        return None
    return args if build_argv(args) == argv else None


class SearchLogs(Tool[SearchLogsArgs]):
    name = "search_logs"
    description = (
        "Search the systemd journal with a regular expression, optionally limited to one unit, "
        "a start time and a minimum priority. Returns the most recent matching lines with "
        "timestamps. Use it instead of piping journalctl into grep, which is not possible."
    )
    Args = SearchLogsArgs

    def execute(self, args: SearchLogsArgs, executor: Executor) -> str:
        argv = build_argv(args)
        result = executor.run(argv, timeout=DEFAULT_TIMEOUT_S)
        header = f"Command: {shlex.join(argv)}"
        # journalctl exits with 1 and prints nothing when --grep matches no entry.
        if result.returncode == 1 and not result.stdout.strip() and not result.stderr.strip():
            return f"{header}\nNo log entries match."
        return f"{header}\n{format_result(result, DEFAULT_TIMEOUT_S)}"
