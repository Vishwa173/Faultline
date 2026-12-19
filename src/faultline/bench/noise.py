"""Harmless distractions added to a scenario after its fault, so the fault is not the only oddity.

A clean system makes a scenario too easy: the only error in the journal is the answer, and a model
trained on such systems learns that shortcut. ``noise_block`` returns shell commands, run as root
by the injection script, that add the kinds of noise a real server has:

- routine log lines (logins, cron runs, package metadata refreshes);
- warnings that look alarming but are harmless;
- unrelated services that run correctly;
- errors from those services that were already resolved, each followed by its recovery.

Rules every noise function follows, all covered by tests:

1. It never breaks anything: no failed units, no files the scenario uses, and listening ports only
   in ``NOISE_PORTS``, a range that templates must not use.
2. It never names the scenario's own service (``exclude``), and never hints at the fault.
3. It is deterministic: everything is drawn from the ``rng`` passed in.
4. It goes through the normal paths (``logger``, systemd units), so it looks like real activity.

Known limitation: the journal stamps every line with the time of injection, so "old" errors are
seconds old rather than hours old.
"""

import random
import shlex
from collections.abc import Iterable

# Listening ports reserved for noise services; templates must not use them.
NOISE_PORTS = range(9100, 9200)

# Names of unrelated services. A template's own service names must come from elsewhere, and the
# ``exclude`` argument removes any overlap.
NOISE_SERVICES = (
    "metrics-exporter",
    "backup-agent",
    "report-builder",
    "cache-warmer",
    "audit-shipper",
    "thumbnailer",
    "mail-relay",
    "search-indexer",
)

_USERS = ("alice", "deploy", "ops", "ci-runner", "backup")

LEVELS = (1, 2, 3)


def _ip(rng: random.Random) -> str:
    return f"10.{rng.randrange(0, 256)}.{rng.randrange(0, 256)}.{rng.randrange(2, 255)}"


def _log(tag: str, priority: str, message: str) -> str:
    """A command that writes one line to the journal under ``tag`` at ``priority``."""
    return f"logger -t {shlex.quote(tag)} -p {shlex.quote(priority)} -- {shlex.quote(message)}"


def routine_line(rng: random.Random) -> str:
    """One everyday log line, of the kind every server writes all day."""
    kind = rng.randrange(6)
    if kind == 0:
        user, port = rng.choice(_USERS), rng.randrange(40000, 65000)
        return _log(
            "sshd",
            "authpriv.info",
            f"Accepted publickey for {user} from {_ip(rng)} port {port} ssh2",
        )
    if kind == 1:
        return _log(
            "sshd",
            "authpriv.info",
            f"Disconnected from user {rng.choice(_USERS)} {_ip(rng)} "
            f"port {rng.randrange(40000, 65000)}",
        )
    if kind == 2:
        job = rng.choice(
            ("run-parts /etc/cron.hourly", "/usr/local/bin/rotate-reports", "/usr/lib64/sa/sa1 1 1")
        )
        return _log("CROND", "cron.info", f"(root) CMD ({job})")
    if kind == 3:
        return _log("dnf", "daemon.info", "Metadata cache refreshed recently.")
    if kind == 4:
        return _log("chronyd", "daemon.info", f"Selected source {_ip(rng)} (pool.ntp.org)")
    return _log("systemd-tmpfiles", "daemon.info", "Cleaning up temporary directories.")


def harmless_warning(rng: random.Random) -> str:
    """A warning that looks alarming but has nothing to do with any fault."""
    kind = rng.randrange(5)
    if kind == 0:
        return _log("chronyd", "daemon.warning", "Can't synchronise: no selectable sources")
    if kind == 1:
        return _log(
            "dnf",
            "daemon.warning",
            "Failed to download metadata for repo 'updates': Cannot download repomd.xml: "
            "Curl error (6): Could not resolve hostname",
        )
    if kind == 2:
        return _log(
            "sshd",
            "authpriv.warning",
            "error: kex_exchange_identification: read: Connection reset by peer",
        )
    if kind == 3:
        return _log(
            "sshd",
            "authpriv.notice",
            f"Invalid user {rng.choice(('admin', 'test', 'oracle', 'ubuntu'))} from "
            f"{_ip(rng)} port {rng.randrange(40000, 65000)}",
        )
    return _log(
        "CROND", "cron.warning", "(root) MAIL (mailed 112 bytes of output but got status 0x004b)"
    )


def service_commands(name: str, port: int) -> list[str]:
    """Commands that install and start a healthy unrelated service listening on ``port``."""
    if port not in NOISE_PORTS:
        raise ValueError(f"noise port {port} is outside {NOISE_PORTS}")
    unit = [
        "[Unit]",
        f"Description={name.replace('-', ' ').capitalize()}",
        "After=network.target",
        "",
        "[Service]",
        "User=nobody",
        f"WorkingDirectory=/var/lib/{name}",
        f"ExecStart=/usr/bin/python3 -m http.server {port} --bind 127.0.0.1",
        "Restart=on-failure",
        "",
        "[Install]",
        "WantedBy=multi-user.target",
    ]
    path = f"/etc/systemd/system/{name}.service"
    # One shell line per command, so every line of a noise block is a whole command.
    body = " ".join(shlex.quote(line) for line in unit)
    return [
        f"install -d -m 0755 /var/lib/{shlex.quote(name)}",
        f"printf '%s\\n' {body} > {shlex.quote(path)}",
        "systemctl daemon-reload",
        f"systemctl enable --now {shlex.quote(name)}.service",
    ]


def resolved_error(rng: random.Random, service: str) -> list[str]:
    """An error from ``service`` followed by its recovery: it looks bad, but it is over."""
    kind = rng.randrange(3)
    if kind == 0:
        failure = f"upstream {_ip(rng)}:5432 unreachable: Connection refused; retrying in 5s"
        recovery = "connected to upstream, resuming"
    elif kind == 1:
        failure = f"write to /var/lib/{service}/spool failed: No space left on device"
        recovery = "spool flushed, 0 items pending"
    else:
        failure = "worker 2 exited with status 1, restarting worker"
        recovery = "worker 2 started"
    return [_log(service, "daemon.err", failure), _log(service, "daemon.info", recovery)]


def noise_block(rng: random.Random, level: int, exclude: Iterable[str] = ()) -> str:
    """Shell commands that add noise at ``level`` 1 (light) to 3 (heavy).

    ``exclude`` lists names the scenario itself uses, such as its service; noise never uses them.
    """
    if level not in LEVELS:
        raise ValueError(f"noise level must be one of {LEVELS}, not {level!r}")
    excluded = set(exclude)
    names = [n for n in NOISE_SERVICES if n not in excluded]
    n_services = {1: 0, 2: 1, 3: 2}[level]
    services = rng.sample(names, n_services)
    ports = rng.sample(NOISE_PORTS, n_services)

    setup: list[str] = []
    for name, port in zip(services, ports, strict=True):
        setup += service_commands(name, port)

    # Log lines are shuffled together, so resolved errors are buried among routine lines.
    lines = [
        routine_line(rng)
        for _ in range(rng.randint(*{1: (6, 12), 2: (10, 20), 3: (20, 40)}[level]))
    ]
    lines += [harmless_warning(rng) for _ in range(level)]
    events = [resolved_error(rng, name) for name in services]
    rng.shuffle(lines)
    for pair in events:
        # The recovery must come after its failure, so each pair is inserted as a unit.
        at = rng.randrange(len(lines) + 1)
        lines[at:at] = pair
    return "\n".join(["# noise", *setup, *lines]) + "\n"
