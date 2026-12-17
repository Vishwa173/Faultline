"""A one-call overview of the machine: the checks almost every diagnosis starts with.

Without it, a model spends its first few steps on uptime, failed units, memory, disks and
sockets, one model call each. Every command here passes the same allowlist check as
``run_command``, so this tool can do nothing the model could not do itself.
"""

import shlex

from faultline.executors import Executor
from faultline.safety.allowlist import validate
from faultline.tools import Tool, ToolArgs, format_result

SECTION_TIMEOUT_S = 5.0
MAX_SECTION_LINES = 25

SECTIONS: list[tuple[str, list[str]]] = [
    ("Uptime and load", ["uptime"]),
    (
        "Failed units",
        ["systemctl", "list-units", "--state=failed", "--no-legend", "--plain", "--no-pager"],
    ),
    ("Memory", ["free", "-h"]),
    # Pseudo file systems that are always full or always empty only distract.
    (
        "Disk usage",
        ["df", "-h", "-x", "tmpfs", "-x", "devtmpfs", "-x", "efivarfs", "-x", "squashfs"],
    ),
    ("Listening TCP sockets", ["ss", "-tlnp"]),
    (
        "Recent errors in the journal (this boot)",
        [
            "journalctl",
            "--no-pager",
            "--quiet",
            "--boot",
            "--priority=err",
            "--lines=15",
            "--output=short-iso",
        ],
    ),
]


class SystemSnapshotArgs(ToolArgs):
    pass


def _section(title: str, argv: list[str], executor: Executor) -> str:
    validate(shlex.join(argv))
    result = executor.run(argv, timeout=SECTION_TIMEOUT_S)
    if result.returncode == 0 and not result.stdout.strip() and not result.stderr.strip():
        body = "(none)"
    else:
        body = format_result(result, SECTION_TIMEOUT_S)
    lines = body.splitlines()
    if len(lines) > MAX_SECTION_LINES:
        omitted = len(lines) - MAX_SECTION_LINES
        lines = lines[:MAX_SECTION_LINES] + [f"[... {omitted} more lines; run the command alone]"]
    return f"## {title} ({shlex.join(argv)})\n" + "\n".join(lines)


class SystemSnapshot(Tool[SystemSnapshotArgs]):
    name = "system_snapshot"
    description = (
        "Overview of the machine in one call: uptime and load, failed systemd units, memory, "
        "disk usage, listening TCP sockets and the latest error-level journal entries. "
        "A good first call for most problems. Takes no arguments."
    )
    Args = SystemSnapshotArgs

    def execute(self, args: SystemSnapshotArgs, executor: Executor) -> str:
        return "\n\n".join(_section(title, argv, executor) for title, argv in SECTIONS)
