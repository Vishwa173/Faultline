"""Path policy for file reads (v1): allowed roots and a secrets denylist.

Paths are resolved on the target system before checking, so ``..`` segments and symlinks
cannot lead outside an allowed root or into a denied file.
"""

import posixpath
from fnmatch import fnmatchcase

# Readable trees. Components may be glob patterns.
ALLOWED_ROOTS = [
    "/etc",
    "/var/log",
    "/proc",
    "/sys",
    "/usr/lib/systemd",
    "/run/systemd",
    "/opt",
    "/home/*/.config",
]

# Glob patterns matched against the whole resolved path.
DENIED_PATHS = [
    "/etc/shadow*",
    "/etc/gshadow*",
    "/etc/security/opasswd",
    "/etc/ssh/ssh_host_*_key",
    "/etc/pki/tls/private/*",
    "/etc/ssl/private/*",
    "/proc/*/environ",  # environment variables often hold credentials
    "/proc/*/mem",
    "/proc/kcore",
    "/proc/kmsg",  # reads block until a kernel message arrives
    "/sys/kernel/debug/*",
]

# Glob patterns matched against the file name alone.
DENIED_NAMES = ["*.key", "*.p12", "*.pfx", "id_*", ".env", "*.env", "*_rsa", "*_ed25519"]


class PathDenied(Exception):
    """The path may not be read. The message is returned to the model."""


def _under(path: str, root: str) -> bool:
    path_parts = path.strip("/").split("/")
    root_parts = root.strip("/").split("/")
    if len(path_parts) < len(root_parts):
        return False
    return all(fnmatchcase(p, r) for p, r in zip(path_parts, root_parts, strict=False))


def check_readable(resolved: str) -> None:
    """Raise ``PathDenied`` unless the already-resolved path may be read."""
    if not posixpath.isabs(resolved):
        raise PathDenied("path must be absolute")
    if not any(_under(resolved, root) for root in ALLOWED_ROOTS):
        raise PathDenied(
            f"{resolved} is outside the readable directories: {', '.join(ALLOWED_ROOTS)}"
        )
    name = posixpath.basename(resolved)
    if any(fnmatchcase(resolved, p) for p in DENIED_PATHS) or any(
        fnmatchcase(name, p) for p in DENIED_NAMES
    ):
        raise PathDenied(f"{resolved} may contain secrets and cannot be read")
