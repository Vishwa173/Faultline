"""Command validation: the argv-prefix allowlist (safety layer 2).

A command is accepted only if it parses without a shell, starts with an allowlisted argv prefix
and carries no denied flag. Everything else is rejected with a message the model can act on.
Commands are never passed to a shell, so the metacharacter check exists to give the model a
clear error, not as the line of defence.
"""

import shlex


class UnsafeCommand(Exception):
    """The command is not permitted. The message is returned to the model."""


# Each entry is an allowed argv prefix. Anything that matches no prefix is rejected.
ALLOWED_PREFIXES: list[tuple[str, ...]] = [
    ("systemctl", "status"),
    ("systemctl", "show"),
    ("systemctl", "cat"),
    ("systemctl", "list-units"),
    ("systemctl", "list-unit-files"),
    ("systemctl", "list-timers"),
    ("systemctl", "is-active"),
    ("systemctl", "is-enabled"),
    ("systemctl", "is-failed"),
    ("journalctl",),
    ("dmesg",),
    ("df",),
    ("free",),
    ("uptime",),
    ("uname",),
    ("ps",),
    ("ss",),
    ("lsblk",),
    ("findmnt",),
    ("stat",),
    ("ls",),
    ("id",),
    ("getent",),
    ("ip", "addr", "show"),
    ("ip", "route", "show"),
    ("ip", "link", "show"),
    ("resolvectl", "status"),
    ("ausearch",),
    ("sestatus",),
    ("getenforce",),
    ("rpm", "-q"),
    ("rpm", "-V"),
    ("openssl", "x509"),
    ("crontab", "-l"),
    ("namei",),
    ("getfacl",),
    ("du",),
    ("timedatectl", "status"),
    ("lsof",),
]

# systemd tools can operate on another host over SSH (-H) or on a container (-M).
_REMOTE_FLAGS = {"-H", "--host", "-M", "--machine"}

# Flags that make an otherwise read-only command write, execute code, leave the machine or
# never exit.
DENIED_FLAGS: dict[str, set[str]] = {
    "systemctl": _REMOTE_FLAGS,
    "timedatectl": _REMOTE_FLAGS,
    "resolvectl": _REMOTE_FLAGS,
    "journalctl": _REMOTE_FLAGS
    | {
        "--vacuum-size",
        "--vacuum-time",
        "--vacuum-files",
        "--rotate",
        "--flush",
        "--sync",
        "--relinquish-var",
        "--smart-relinquish-var",
        "--setup-keys",
        "--update-catalog",
        "--cursor-file",  # writes the cursor back to the file
        "--image",  # mounts a disk image
        "-f",
        "--follow",  # never exits
    },
    "dmesg": {
        "-c",
        "--read-clear",
        "-C",
        "--clear",
        "-n",
        "--console-level",
        "-D",
        "--console-off",
        "-E",
        "--console-on",
        "-w",
        "--follow",
        "-W",
        "--follow-new",
    },
    "ss": {"-K", "--kill", "-D", "--diag"},  # close sockets; dump to a file
    # rpm expands macros, and %(...) runs a shell command; --pipe runs one directly.
    "rpm": {
        "-E",
        "--eval",
        "-D",
        "--define",
        "--undefine",
        "--pipe",
        "--macros",
        "--rcfile",
        "--load",
    },
    "openssl": {"-out", "-CAcreateserial", "-engine", "-provider", "-provider-path"},
    "crontab": {"-r", "-e", "-i"},
    "findmnt": {"-p", "--poll"},  # never exits
    "ausearch": {"--checkpoint"},  # writes the checkpoint file
}

# Commands whose options are single-dash words (e.g. "-noout"), never bundled short flags.
_NO_BUNDLING = {"openssl"}

FORBIDDEN_CHARS = set(";|&`$<>\\\n\r\0")

_ALLOWED_SUMMARY = ", ".join(" ".join(p) for p in ALLOWED_PREFIXES)


def _denied_flag(program: str, arg: str, denied: set[str]) -> str | None:
    """Return the denied flag that ``arg`` invokes, or None."""
    if not arg.startswith("-") or arg == "-":
        return None
    if arg == "--":
        # The end-of-options marker would make later denied flags look like positional
        # arguments to this check, so it is refused outright.
        return "--"

    if arg.startswith("--"):
        name = arg.split("=", 1)[0]
        # getopt_long accepts any unambiguous prefix of a long option, so "--fol" means
        # "--follow". Reject a name that is a prefix of any denied long option.
        return next((f for f in denied if f.startswith("--") and f.startswith(name)), None)

    if program in _NO_BUNDLING:
        name = arg.split("=", 1)[0]
        return name if name in denied else None

    # Bundled short flags: "-cT" is "-c -T", so "dmesg -cT" must not pass.
    return next((f"-{ch}" for ch in arg[1:] if f"-{ch}" in denied), None)


def _is_allowed(command: str) -> bool:
    try:
        validate(command)
    except UnsafeCommand:
        return False
    return True


def validate(command: str) -> list[str]:
    """Return the argv for an allowed command, or raise ``UnsafeCommand``."""
    if bad := FORBIDDEN_CHARS.intersection(command):
        shown = "".join(sorted(repr(c)[1:-1] for c in bad))
        message = (
            f"shell syntax is not supported (found {shown}). Commands run without a shell, "
            "so pipes, redirects, '&&', variables and command substitution never work."
        )
        if "|" in bad and _is_allowed(first := command.split("|", 1)[0].strip()):
            # Models reach for pipes out of habit; naming the exact alternative stops retries.
            message += (
                f" Run '{first}' on its own, or narrow it with its own options "
                "(e.g. journalctl -g PATTERN, findmnt /PATH, systemctl status UNIT)."
            )
        raise UnsafeCommand(message)
    try:
        argv = shlex.split(command)
    except ValueError as e:
        raise UnsafeCommand(f"could not parse the command: {e}") from None
    if not argv:
        raise UnsafeCommand("empty command")

    if not any(tuple(argv[: len(p)]) == p for p in ALLOWED_PREFIXES):
        raise UnsafeCommand(
            f"{' '.join(argv[:2])!r} is not on the read-only allowlist. "
            f"Allowed command prefixes: {_ALLOWED_SUMMARY}."
        )

    program = argv[0]
    denied = DENIED_FLAGS.get(program, set())
    for arg in argv[1:]:
        if flag := _denied_flag(program, arg, denied):
            raise UnsafeCommand(
                f"{program} option {flag} is not allowed "
                "(it modifies state, runs code, reaches another host or never exits)"
            )
    return argv
