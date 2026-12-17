"""A one-call overview of the machine: the checks almost every diagnosis starts with.

Without it, a model spends its first few steps on uptime, failed units, memory, disks and
sockets, one model call each. Every command here passes the same allowlist check as
``run_command``, so this tool can do nothing the model could not do itself.

Units that are failed or restarting are listed together, because a service in a crash loop
(``Restart=on-failure``) spends its time in ``activating``/``auto-restart`` and is never
``failed``. The last journal lines of each such unit follow, since they usually hold the
error itself. Some programs, Python among them, write errors to standard output, which the
journal records at info priority, so the error-level section alone misses them.
"""

import re
import shlex

from faultline.executors import ExecResult, Executor
from faultline.safety.allowlist import validate
from faultline.tools import Tool, ToolArgs, format_result

SECTION_TIMEOUT_S = 5.0
MAX_SECTION_LINES = 25
UNIT_LOG_LINES = 10
MAX_UNIT_LOGS = 3

PROBLEM_UNITS = [
    "systemctl",
    "list-units",
    "--state=failed,activating,auto-restart",
    "--no-legend",
    "--plain",
    "--no-pager",
]
# A unit name such as "webapp.service" or "getty@tty1.service". Names with systemd escapes
# ("dev-sda1\x2d.mount") are left out: the allowlist refuses backslashes, and such units
# still appear in the list.
UNIT_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9@._:-]*\.[a-z]+")

SECTIONS: list[tuple[str, list[str]]] = [
    ("Uptime and load", ["uptime"]),
    ("Failed or restarting units", PROBLEM_UNITS),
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


def unit_log_argv(unit: str) -> list[str]:
    return [
        "journalctl",
        "--no-pager",
        "--quiet",
        f"--unit={unit}",
        f"--lines={UNIT_LOG_LINES}",
        "--output=short-iso",
    ]


def problem_units(listing: str) -> list[str]:
    """Unit names from ``systemctl list-units --plain --no-legend`` output, in order."""
    units = []
    for line in listing.splitlines():
        # Without --plain, systemd marks failed units with a leading bullet.
        words = [w for w in line.split() if w not in ("●", "*")]
        name = words[0] if words else ""
        if UNIT_NAME.fullmatch(name) and name not in units:
            units.append(name)
    return units


def _section(title: str, argv: list[str], executor: Executor) -> tuple[str, ExecResult]:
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
    return f"## {title} ({shlex.join(argv)})\n" + "\n".join(lines), result


class SystemSnapshot(Tool[SystemSnapshotArgs]):
    name = "system_snapshot"
    description = (
        "Overview of the machine in one call: uptime and load, failed or restarting systemd "
        "units with their latest log lines, memory, disk usage, listening TCP sockets and the "
        "latest error-level journal entries. A good first call for most problems. Takes no "
        "arguments."
    )
    Args = SystemSnapshotArgs

    def execute(self, args: SystemSnapshotArgs, executor: Executor) -> str:
        parts = []
        for title, argv in SECTIONS:
            text, result = _section(title, argv, executor)
            parts.append(text)
            if argv is PROBLEM_UNITS:
                parts += self._unit_logs(problem_units(result.stdout), executor)
        return "\n\n".join(parts)

    @staticmethod
    def _unit_logs(units: list[str], executor: Executor) -> list[str]:
        parts = [
            _section(f"Latest log lines of {unit}", unit_log_argv(unit), executor)[0]
            for unit in units[:MAX_UNIT_LOGS]
        ]
        if len(units) > MAX_UNIT_LOGS:
            rest = ", ".join(units[MAX_UNIT_LOGS:])
            parts.append(f"[Logs not shown for {rest}; use search_logs with unit.]")
        return parts
