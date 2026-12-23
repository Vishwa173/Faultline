"""Make log-replay recordings: capture a boot's logs on a real machine and sanitise them.

A recording leaves the machine it was made on, so everything that identifies the machine or
its owner is replaced before it is written: the host name and user name (also inside paths),
MAC and IP addresses, UUIDs and other long hex IDs, serial numbers, e-mail addresses and Wi-Fi
network names. Secrets go through the same redactor as tool output. Journal entries from user
sessions (UID 1000 and up) are dropped, since a boot or kernel fault does not need them and they
hold the most personal data. Replacements are consistent (one MAC always becomes the same fake
MAC), so the logs still read as one system.

``lint`` checks a recording for anything that still looks identifying; the self-test runs it on
every replay template. Sanitising is pattern-based: read a recording before publishing it.
"""

import ipaddress
import json
import re
import shlex
import subprocess
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import yaml

from faultline.executors.replay import JOURNAL_FIELDS
from faultline.safety.redact import redact

HOST = "fedora-laptop"
USER = "user"

_MAC = re.compile(r"\b(?:[0-9a-fA-F]{2}[:-]){5}[0-9a-fA-F]{2}\b")
_OCTET = r"(?:25[0-5]|2[0-4]\d|1?\d?\d)"
_IPV4 = re.compile(rf"(?<![\w.:/-]){_OCTET}(?:\.{_OCTET}){{3}}(?![\w.-])")
# Candidates only: _v6 keeps those that are real IPv6 addresses written with "::" or all eight
# groups, so clock times (12:34:56) and MAC addresses are left alone.
_IPV6 = re.compile(r"(?<![\w:])[0-9a-fA-F]{0,4}(?::[0-9a-fA-F]{0,4}){2,7}(?![\w:])")
_HEX = "[0-9a-fA-F]"
_UUID = re.compile(rf"\b{_HEX}{{8}}-{_HEX}{{4}}-{_HEX}{{4}}-{_HEX}{{4}}-{_HEX}{{12}}\b")
_HEX_ID = re.compile(r"\b[0-9a-f]{32}\b")
_EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_SERIAL = re.compile(r"(?i)(\bserial(?:[ _]?(?:number|no))?\s*[:=]\s*)([^\s,;)]+)")
_SSID = re.compile(r"""(?i)(\bssid\s*[:=]?\s*)(['"])(.*?)\2""")
_HOME = re.compile(r"/home/([A-Za-z0-9._-]+)")
# Addresses that identify nothing: loopback, unspecified, broadcast, documentation ranges.
_KEEP_V4 = re.compile(r"^(?:127\.|0\.0\.0\.0$|255\.255\.255\.255$|192\.0\.2\.)")


@dataclass
class Sanitiser:
    host: str
    user: str
    maps: dict[str, dict[str, str]] = field(default_factory=dict)

    def _fake(self, kind: str, value: str, make) -> str:
        table = self.maps.setdefault(kind, {})
        if value not in table:
            table[value] = make(len(table) + 1)
        return table[value]

    def text(self, s: str) -> str:
        s, _ = redact(s)
        if self.host:
            s = re.sub(re.escape(self.host), HOST, s, flags=re.IGNORECASE)
        s = _HOME.sub(f"/home/{USER}", s)
        if self.user:
            s = re.sub(rf"\b{re.escape(self.user)}\b", USER, s)
        s = _EMAIL.sub("user@example.com", s)
        s = _SERIAL.sub(lambda m: m.group(1) + "REDACTED", s)
        s = _SSID.sub(lambda m: f"{m.group(1)}{m.group(2)}wifi-network{m.group(2)}", s)
        s = _IPV6.sub(lambda m: _v6(self, m.group()), s)
        s = _MAC.sub(lambda m: self._fake("mac", m.group().lower(), _fake_mac), s)
        s = _UUID.sub(lambda m: self._fake("uuid", m.group().lower(), _fake_uuid), s)
        s = _HEX_ID.sub(lambda m: self._fake("id", m.group(), lambda n: f"{n:032x}"), s)
        s = _IPV4.sub(lambda m: _v4(self, m.group()), s)
        return s


def _fake_mac(n: int) -> str:
    return f"02:00:00:00:{n // 256:02x}:{n % 256:02x}"


def _fake_uuid(n: int) -> str:
    return f"00000000-0000-4000-8000-{n:012x}"


def _v4(san: Sanitiser, value: str) -> str:
    if _KEEP_V4.match(value):
        return value
    return san._fake("ipv4", value, lambda n: f"192.0.2.{n}")


def _v6(san: Sanitiser, value: str) -> str:
    if "::" not in value and value.count(":") != 7:
        return value
    try:
        ipaddress.IPv6Address(value)
    except ValueError:
        return value
    low = value.lower()
    if low in ("::1", "::") or low.startswith("2001:db8:"):
        return value
    if low.startswith("fe80:"):
        return san._fake("ipv6", low, lambda n: f"fe80::{n:x}")
    return san._fake("ipv6", low, lambda n: f"2001:db8::{n:x}")


def _message(raw: object) -> str:
    # journalctl -o json writes a non-UTF-8 message as an array of byte values.
    if isinstance(raw, list):
        return bytes(raw).decode("utf-8", errors="replace")
    return str(raw)


def record(
    out: Path,
    boot: str,
    files: list[str],
    commands: list[str],
    host: str,
    user: str,
    since: str | None = None,
    until: str | None = None,
) -> dict[str, int]:
    """Capture boot ``boot``'s journal (and the given files and commands) into ``out``,
    sanitised. Returns counts of what was replaced."""
    argv = ["journalctl", "--no-pager", "-o", "json", "-b", boot]
    if since:
        argv.append(f"--since={since}")
    if until:
        argv.append(f"--until={until}")
    raw = subprocess.run(argv, capture_output=True, text=True, check=True).stdout
    san = Sanitiser(host, user)
    entries = []
    for line in raw.splitlines():
        entry = json.loads(line)
        if entry.get("_TRANSPORT") != "kernel" and int(entry.get("_UID", 0)) >= 1000:
            continue  # a user session's own messages
        kept = {k: entry[k] for k in JOURNAL_FIELDS if k in entry}
        kept["MESSAGE"] = san.text(_message(entry.get("MESSAGE", "")))
        for k in ("SYSLOG_IDENTIFIER", "_COMM", "_SYSTEMD_UNIT", "UNIT"):
            if k in kept:
                kept[k] = san.text(str(kept[k]))
        entries.append(kept)
    if not entries:
        raise ValueError(f"journalctl -b {boot} returned no entries")

    out.mkdir(parents=True, exist_ok=False)
    (out / "journal.jsonl").write_text("".join(json.dumps(e) + "\n" for e in entries))
    for path in files:
        target = out / "files" / path.lstrip("/")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(san.text(Path(path).read_text(errors="replace")))
    captured = []
    for command in commands:
        done = subprocess.run(shlex.split(command), capture_output=True, text=True)
        captured.append({
            "command": command,
            "stdout": san.text(done.stdout),
            "stderr": san.text(done.stderr),
            "returncode": done.returncode,
        })  # fmt: skip
    if captured:
        (out / "commands.yaml").write_text(yaml.safe_dump(captured, sort_keys=False))
    stamps = [int(e["__REALTIME_TIMESTAMP"]) for e in entries]
    local = datetime.now().astimezone().tzinfo

    def iso(us: int) -> str:
        return datetime.fromtimestamp(us / 1e6, UTC).astimezone(local).isoformat()

    meta = {"hostname": HOST, "boot_start": iso(min(stamps)), "now": iso(max(stamps))}
    (out / "recording.yaml").write_text(yaml.safe_dump(meta, sort_keys=False))
    return {kind: len(table) for kind, table in san.maps.items()} | {"entries": len(entries)}


def lint(root: Path, forbidden: list[str] = ()) -> list[str]:
    """Things in a recording that still look identifying, as ``file: problem`` lines."""
    problems = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        text = path.read_text(errors="replace")
        name = path.relative_to(root).as_posix()
        for word in forbidden:
            if word and re.search(re.escape(word), text, re.IGNORECASE):
                problems.append(f"{name}: contains {word!r}")
        for m in _MAC.finditer(text):
            if not m.group().lower().startswith("02:00:00:00:"):
                problems.append(f"{name}: MAC address {m.group()}")
        for m in _IPV4.finditer(text):
            if not _KEEP_V4.match(m.group()):
                problems.append(f"{name}: IPv4 address {m.group()}")
        for m in _EMAIL.finditer(text):
            if m.group() != "user@example.com":
                problems.append(f"{name}: e-mail address {m.group()}")
        for m in _HOME.finditer(text):
            if m.group(1) != USER:
                problems.append(f"{name}: home directory {m.group()}")
        for m in _UUID.finditer(text):
            if not m.group().startswith("00000000-0000-4000-8000-"):
                problems.append(f"{name}: UUID {m.group()}")
    return problems
