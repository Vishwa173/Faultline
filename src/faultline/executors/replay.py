"""Executor that serves recorded logs: for faults a container cannot reproduce.

A boot hang, a GPU driver race or a kernel OOM on a real laptop cannot be injected into a
sandbox. Such a scenario is recorded once on the machine that had it, sanitised, and replayed:
the agent uses the same tools, and this executor answers them from the recording.

A recording is a folder:

- ``recording.yaml``: the host name the logs use, the boot's start time, and the moment the
  recording stands for ("now", for ``--since -1h``).
- ``journal.jsonl``: the journal of the recorded boot, one ``journalctl -o json`` object per
  line (only the fields listed in ``JOURNAL_FIELDS`` are kept).
- ``files/``: files the agent may read, at their absolute paths (``files/etc/default/grub``).
- ``commands.yaml``: outputs of other commands captured on the machine, by command line.

``journalctl`` and ``dmesg`` are answered from the journal with the options agents use; other
commands only if they were captured. An unsupported option or an uncaptured command gets an
error that says so, rather than a guess.
"""

import hashlib
import json
import posixpath
import re
import shlex
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

import yaml

from faultline.executors import ExecResult, ExecutorError

# Journal fields a recording keeps. Everything else (machine and boot IDs, cursors, command
# lines, user IDs) is dropped when a recording is made.
JOURNAL_FIELDS = (
    "__REALTIME_TIMESTAMP",
    "MESSAGE",
    "PRIORITY",
    "SYSLOG_IDENTIFIER",
    "_PID",
    "_COMM",
    "_SYSTEMD_UNIT",
    "UNIT",
    "_TRANSPORT",
)
PRIORITIES = ("emerg", "alert", "crit", "err", "warning", "notice", "info", "debug")
DEFAULT_LINES = 10


@dataclass
class Recording:
    hostname: str
    boot_start: datetime
    now: datetime
    utc_offset: timedelta
    journal: list[dict[str, str]]
    files: dict[str, bytes]
    commands: dict[str, ExecResult]
    digest: str = ""
    root: Path = field(default_factory=Path)


def _parse_time(text: str) -> datetime:
    return datetime.fromisoformat(text).astimezone(UTC)


def load_recording(root: Path) -> Recording:
    """Read a recording folder. Its digest covers every file in it."""
    try:
        meta = yaml.safe_load((root / "recording.yaml").read_text())
        journal = [
            json.loads(line)
            for line in (root / "journal.jsonl").read_text().splitlines()
            if line.strip()
        ]
    except (OSError, ValueError, yaml.YAMLError) as e:
        raise ExecutorError(f"{root}: not a usable recording: {e}") from None
    files = {
        "/" + p.relative_to(root / "files").as_posix(): p.read_bytes()
        for p in sorted((root / "files").rglob("*"))
        if p.is_file()
    }
    commands: dict[str, ExecResult] = {}
    commands_file = root / "commands.yaml"
    if commands_file.exists():
        for entry in yaml.safe_load(commands_file.read_text()) or []:
            commands[_normalise(shlex.split(entry["command"]))] = ExecResult(
                stdout=entry.get("stdout", ""),
                stderr=entry.get("stderr", ""),
                returncode=int(entry.get("returncode", 0)),
            )
    sha = hashlib.sha256()
    for p in sorted(root.rglob("*")):
        if p.is_file():
            sha.update(p.relative_to(root).as_posix().encode() + b"\0" + p.read_bytes() + b"\0")
    boot_start = _parse_time(str(meta["boot_start"]))
    return Recording(
        hostname=meta["hostname"],
        boot_start=boot_start,
        now=_parse_time(str(meta["now"])),
        utc_offset=datetime.fromisoformat(str(meta["boot_start"])).utcoffset() or timedelta(),
        journal=journal,
        files=files,
        commands=commands,
        digest=sha.hexdigest(),
        root=root,
    )


def _normalise(argv: list[str]) -> str:
    """A command line as a lookup key: pager options make no difference to the output."""
    return shlex.join(a for a in argv if a not in ("--no-pager", "-l", "--full"))


class _Unsupported(Exception):
    pass


@dataclass
class _JournalQuery:
    kernel: bool = False
    units: list[str] = field(default_factory=list)
    identifiers: list[str] = field(default_factory=list)
    grep: str | None = None
    max_priority: int = 7
    min_priority: int = 0
    lines: int | None = None
    reverse: bool = False
    since: datetime | None = None
    until: datetime | None = None
    output: str = "short"


# journalctl options that change nothing in a recording.
_IGNORED = {"--no-pager", "-q", "--quiet", "-x", "--catalog", "-e", "--pager-end", "-a", "--all",
            "-l", "--full", "--no-full", "--no-hostname", "--utc", "-m", "--merge"}  # fmt: skip
_WITH_VALUE = {"-u": "unit", "--unit": "unit", "-g": "grep", "--grep": "grep", "-p": "priority",
               "--priority": "priority", "-n": "lines", "--lines": "lines", "-o": "output",
               "--output": "output", "-S": "since", "--since": "since", "-U": "until",
               "--until": "until", "-t": "identifier", "--identifier": "identifier",
               "-b": "boot", "--boot": "boot"}  # fmt: skip
# Options whose value is optional (-b alone means this boot, -n alone means 10 lines).
_OPTIONAL_VALUE = {"boot", "lines"}


class ReplayExecutor:
    def __init__(self, recording: Recording) -> None:
        self.rec = recording

    # --- Executor protocol -------------------------------------------------------------------

    def run(self, argv: list[str], timeout: float) -> ExecResult:
        if not argv:
            return ExecResult("", "empty command", 1)
        name = posixpath.basename(argv[0])
        try:
            if name == "journalctl":
                return self._journalctl(argv[1:])
            if name == "dmesg":
                return self._dmesg(argv[1:])
        except _Unsupported as e:
            return ExecResult("", f"{name}: {e} (not available in this recorded session)", 1)
        recorded = self.rec.commands.get(_normalise(argv))
        if recorded is not None:
            return recorded
        captured = ", ".join(sorted(self.rec.commands)) or "none"
        return ExecResult(
            "",
            f"{shlex.join(argv)}: not captured on this machine. This session replays logs "
            f"recorded on the affected machine; journalctl, dmesg and read_file work, and these "
            f"commands were captured: {captured}.",
            1,
        )

    def realpath(self, path: str) -> str:
        return posixpath.normpath(path)

    def read_bytes(self, path: str, max_bytes: int) -> bytes:
        if path in self.rec.files:
            return self.rec.files[path][:max_bytes]
        if any(f.startswith(path.rstrip("/") + "/") for f in self.rec.files):
            raise OSError(f"{path} is not a regular file")
        raise FileNotFoundError(path)

    # --- journalctl ----------------------------------------------------------------------------

    def _parse(self, args: list[str]) -> _JournalQuery:
        q = _JournalQuery()
        i = 0
        while i < len(args):
            arg = args[i]
            i += 1
            if arg in _IGNORED:
                continue
            if arg in ("-k", "--dmesg"):
                q.kernel = True
                continue
            if arg in ("-r", "--reverse"):
                q.reverse = True
                continue
            if arg == "--list-boots":
                raise _Unsupported("--list-boots: only one boot was recorded, use -b")
            key, value = arg, None
            if arg.startswith("--") and "=" in arg:
                key, value = arg.split("=", 1)
            elif len(arg) > 2 and arg[:2] in _WITH_VALUE and not arg.startswith("--"):
                key, value = arg[:2], arg[2:]
            what = _WITH_VALUE.get(key)
            if what is None:
                raise _Unsupported(f"option {arg}")
            if value is None:
                nxt = args[i] if i < len(args) else None
                if what == "boot":
                    takes = nxt is not None and bool(re.fullmatch(r"-?\d+|[0-9a-f]{32}", nxt))
                elif what == "lines":
                    takes = nxt is not None and bool(re.fullmatch(r"\+?\d+", nxt))
                elif what in ("since", "until"):
                    takes = nxt is not None  # "-1h" is a value, not an option
                else:
                    takes = nxt is not None and not nxt.startswith("-")
                if takes:
                    value = nxt
                    i += 1
                elif what not in _OPTIONAL_VALUE:
                    raise _Unsupported(f"option {arg} needs a value")
            self._apply(q, what, value)
        return q

    def _apply(self, q: _JournalQuery, what: str, value: str | None) -> None:
        if what == "unit":
            assert value is not None
            q.units.append(value if "." in value else value + ".service")
        elif what == "identifier":
            assert value is not None
            q.identifiers.append(value)
        elif what == "grep":
            q.grep = value
        elif what == "lines":
            q.lines = DEFAULT_LINES if value is None else int(value.lstrip("+") or DEFAULT_LINES)
        elif what == "output":
            if value not in ("short", "short-iso", "short-precise", "short-monotonic", "cat"):
                raise _Unsupported(f"--output={value}")
            q.output = value
        elif what == "priority":
            assert value is not None
            low, _, high = value.partition("..")
            if high:
                q.min_priority, q.max_priority = _priority(low), _priority(high)
            else:
                q.max_priority = _priority(low)
        elif what == "boot":
            if value not in (None, "", "0", "-0") and not re.fullmatch(r"[0-9a-f]{32}", value):
                raise _Unsupported(f"boot {value}: only the affected boot was recorded (-b 0)")
        elif what in ("since", "until"):
            assert value is not None
            moment = self._moment(value)
            if what == "since":
                q.since = moment
            else:
                q.until = moment

    def _moment(self, text: str) -> datetime:
        local = timezone(self.rec.utc_offset)
        now = self.rec.now
        if text == "now":
            return now
        if text in ("today", "yesterday"):
            day = now.astimezone(local).replace(hour=0, minute=0, second=0, microsecond=0)
            return day - timedelta(days=1 if text == "yesterday" else 0)
        rel = re.fullmatch(r"([+-])(\d+)\s*(s|sec|min|m|h|hour|hours|d|day|days)", text)
        if rel:
            sign, amount, unit = rel.groups()
            seconds = {"s": 1, "sec": 1, "m": 60, "min": 60, "h": 3600, "hour": 3600,
                       "hours": 3600, "d": 86400, "day": 86400, "days": 86400}[unit]  # fmt: skip
            delta = timedelta(seconds=int(amount) * seconds)
            return now - delta if sign == "-" else now + delta
        try:
            moment = datetime.fromisoformat(text)
        except ValueError:
            raise _Unsupported(f"time {text!r}") from None
        if moment.tzinfo is None:
            moment = moment.replace(tzinfo=local)
        return moment.astimezone(UTC)

    def _select(self, q: _JournalQuery) -> list[dict[str, str]]:
        pattern = None
        if q.grep is not None:
            flags = 0 if any(c.isupper() for c in q.grep) else re.IGNORECASE
            try:
                pattern = re.compile(q.grep, flags)
            except re.error as e:
                raise _Unsupported(f"--grep: bad pattern: {e}") from None
        chosen = []
        for entry in self.rec.journal:
            if q.kernel and entry.get("_TRANSPORT") != "kernel":
                continue
            if q.units and not ({entry.get("_SYSTEMD_UNIT"), entry.get("UNIT")} & set(q.units)):
                continue
            if q.identifiers and entry.get("SYSLOG_IDENTIFIER") not in q.identifiers:
                continue
            priority = int(entry.get("PRIORITY", 6))
            if not q.min_priority <= priority <= q.max_priority:
                continue
            when = _when(entry)
            if (q.since and when < q.since) or (q.until and when > q.until):
                continue
            if pattern and not pattern.search(str(entry.get("MESSAGE", ""))):
                continue
            chosen.append(entry)
        if q.lines is not None:
            chosen = chosen[-q.lines :] if q.lines else []
        return chosen[::-1] if q.reverse else chosen

    def _journalctl(self, args: list[str]) -> ExecResult:
        q = self._parse(args)
        entries = self._select(q)
        if not entries:
            # journalctl prints nothing and exits 1 when --grep matches nothing.
            return ExecResult("", "", 1) if q.grep else ExecResult("-- No entries --\n", "", 0)
        return ExecResult("\n".join(self._format(e, q.output) for e in entries) + "\n", "", 0)

    def _format(self, entry: dict[str, str], output: str) -> str:
        message = str(entry.get("MESSAGE", ""))
        if output == "cat":
            return message
        when = _when(entry).astimezone(timezone(self.rec.utc_offset))
        ident = entry.get("SYSLOG_IDENTIFIER") or entry.get("_COMM") or "unknown"
        pid = entry.get("_PID")
        source = f"{ident}[{pid}]" if pid and entry.get("_TRANSPORT") != "kernel" else ident
        if output == "short-iso":
            stamp = when.isoformat(timespec="seconds")
        elif output == "short-precise":
            stamp = when.strftime("%b %d %H:%M:%S.%f")
        elif output == "short-monotonic":
            stamp = f"[{(_when(entry) - self.rec.boot_start).total_seconds():12.6f}]"
        else:
            stamp = when.strftime("%b %d %H:%M:%S")
        return f"{stamp} {self.rec.hostname} {source}: {message}"

    # --- dmesg -----------------------------------------------------------------------------------

    def _dmesg(self, args: list[str]) -> ExecResult:
        human = False
        levels: set[int] | None = None
        i = 0
        while i < len(args):
            arg = args[i]
            i += 1
            if arg in ("-T", "--ctime"):
                human = True
            elif arg in ("-H", "--human", "-L", "--color", "-x", "--decode", "-k", "--kernel"):
                continue
            elif arg in ("-l", "--level") or arg.startswith("--level="):
                value = arg.split("=", 1)[1] if "=" in arg else (args[i] if i < len(args) else "")
                if "=" not in arg:
                    i += 1
                try:
                    levels = {PRIORITIES.index(v) for v in value.split(",")}
                except ValueError:
                    raise _Unsupported(f"level {value!r}") from None
            else:
                raise _Unsupported(f"option {arg}")
        lines = []
        for entry in self.rec.journal:
            if entry.get("_TRANSPORT") != "kernel":
                continue
            if levels is not None and int(entry.get("PRIORITY", 6)) not in levels:
                continue
            when = _when(entry)
            if human:
                stamp = when.astimezone(timezone(self.rec.utc_offset)).strftime(
                    "%a %b %d %H:%M:%S %Y"
                )
            else:
                stamp = f"{(when - self.rec.boot_start).total_seconds():12.6f}"
            lines.append(f"[{stamp}] {entry.get('MESSAGE', '')}")
        return ExecResult("\n".join(lines) + ("\n" if lines else ""), "", 0)


def _priority(text: str) -> int:
    if text.isdigit() and 0 <= int(text) <= 7:
        return int(text)
    if text in PRIORITIES:
        return PRIORITIES.index(text)
    if text in ("error", "warn", "emergency", "critical", "panic"):
        return {"error": 3, "warn": 4, "emergency": 0, "critical": 2, "panic": 0}[text]
    raise _Unsupported(f"priority {text!r}")


def _when(entry: dict[str, str]) -> datetime:
    return datetime.fromtimestamp(int(entry["__REALTIME_TIMESTAMP"]) / 1e6, UTC)
