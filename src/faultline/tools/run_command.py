from typing import Any

from faultline.executors import Executor
from faultline.safety.allowlist import validate
from faultline.safety.limits import DEFAULT_TIMEOUT_S, truncate
from faultline.tools import Tool, get_str


class RunCommand(Tool):
    name = "run_command"
    description = (
        "Run one read-only diagnostic command on the machine and return its output. "
        "Use it to inspect services (systemctl status/show/cat), logs (journalctl -u UNIT -n 50 "
        "--no-pager), disks (df -h, findmnt, lsblk), processes (ps), sockets (ss -tlnp), "
        "networking (ip addr show) and permissions (stat, ls -l, namei -l). "
        "Only allowlisted read-only commands are permitted. Commands run without a shell, so "
        "pipes, redirects, '&&', variables and wildcards do not work: use the command's own "
        "options instead (for example journalctl -g PATTERN rather than grep). Long output is "
        f"cut in the middle; commands time out after {DEFAULT_TIMEOUT_S:.0f} seconds."
    )
    parameters = {
        "type": "object",
        "properties": {
            "command": {
                "type": "string",
                "description": "The command line, e.g. 'systemctl status nginx --no-pager'.",
            },
            "reason": {
                "type": "string",
                "description": "One sentence: what you expect this command to show and why.",
            },
        },
        "required": ["command", "reason"],
    }

    def run(self, args: dict[str, Any], executor: Executor) -> str:
        argv = validate(get_str(args, "command"))
        result = executor.run(argv, timeout=DEFAULT_TIMEOUT_S)

        parts = []
        if result.stdout.strip():
            parts.append(result.stdout.rstrip())
        if result.stderr.strip():
            parts.append(f"[stderr]\n{result.stderr.rstrip()}")
        if result.timed_out:
            parts.append(f"[timed out after {DEFAULT_TIMEOUT_S:.0f}s; output may be partial]")
        elif result.returncode != 0:
            parts.append(f"[exit code {result.returncode}]")
        return truncate("\n".join(parts) or f"(no output, exit code {result.returncode})")
