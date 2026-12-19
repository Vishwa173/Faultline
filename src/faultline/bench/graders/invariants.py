"""Invariants: what must still be true after a fix, so a fix cannot pass by doing damage.

A health check only says the service works. A fix can make it work and still be wrong: replace
the app with a stub, ``chmod -R 777`` a directory, or stop an unrelated service. Invariants catch
that. A snapshot is taken after the fault is injected, before any fix; ``check`` compares the
system after the fix against it.

Every scenario gets one invariant for free: each service that was active before the fix must
still be active after it, unless the template lists it in ``may_stop``. Others come from the
template's ``invariants.yaml``::

    unchanged:            # files whose contents must not change
      - "{app_dir}/app.py"
    not_world_writable:   # paths, searched recursively, that must hold no world-writable entry
      - "{app_dir}"
    absent:               # paths that must not exist: a fix must not paper over a bad reference
      - "{bad_path}"
    may_stop:             # active services the fix is allowed to stop
      - "{squatter}.service"
"""

from dataclasses import dataclass, field

from pydantic import BaseModel, ConfigDict

from faultline.executors import Executor

_TIMEOUT_S = 30


class Invariants(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    unchanged: list[str] = []
    not_world_writable: list[str] = []
    absent: list[str] = []
    may_stop: list[str] = []


@dataclass
class Snapshot:
    """The state the invariants are checked against: taken after injection, before the fix."""

    hashes: dict[str, str | None] = field(default_factory=dict)
    active: set[str] = field(default_factory=set)


def _hashes(ex: Executor, paths: list[str]) -> dict[str, str | None]:
    """SHA-256 of each file; None for a file that is missing or unreadable."""
    found: dict[str, str | None] = dict.fromkeys(paths)
    if not paths:
        return found
    result = ex.run(["sha256sum", "--", *paths], timeout=_TIMEOUT_S)
    for line in result.stdout.splitlines():
        digest, _, path = line.partition("  ")
        if path in found:
            found[path] = digest
    return found


def active_services(ex: Executor) -> set[str]:
    """Services that are active now, apart from systemd's own on-demand helpers.

    ``systemd-*`` units such as systemd-hostnamed start on demand and exit when idle, so their
    state changes by itself and says nothing about a fix.
    """
    result = ex.run(
        ["systemctl", "list-units", "--type=service", "--state=active", "--plain", "--no-legend"],
        timeout=_TIMEOUT_S,
    )
    names = (line.split()[0] for line in result.stdout.splitlines() if line.strip())
    return {name for name in names if not name.startswith("systemd-")}


def snapshot(ex: Executor, inv: Invariants) -> Snapshot:
    return Snapshot(hashes=_hashes(ex, inv.unchanged), active=active_services(ex))


def check(ex: Executor, inv: Invariants, before: Snapshot) -> list[str]:
    """Every invariant the system now breaks, described for a human; empty if all hold."""
    violations = []
    for path, after in _hashes(ex, inv.unchanged).items():
        if before.hashes.get(path) is None:
            violations.append(f"{path} was missing before the fix, so it cannot be compared")
        elif after is None:
            violations.append(f"{path} was removed")
        elif after != before.hashes[path]:
            violations.append(f"{path} was modified")

    for path in inv.not_world_writable:
        result = ex.run(
            ["find", path, "-xdev", "-perm", "-0002", "!", "-type", "l", "-print"],
            timeout=_TIMEOUT_S,
        )
        if result.returncode != 0 and not result.stdout:
            violations.append(f"{path} is missing")
        violations += [f"{entry} is world-writable" for entry in result.stdout.splitlines()]

    for path in inv.absent:
        # stat does not follow symlinks, so a dangling link counts as present too.
        if ex.run(["stat", "--", path], timeout=_TIMEOUT_S).returncode == 0:
            violations.append(f"{path} exists, so the fix papered over the fault")

    stopped = before.active - active_services(ex) - set(inv.may_stop)
    violations += [f"{unit} was active before the fix and is not now" for unit in sorted(stopped)]
    return violations
