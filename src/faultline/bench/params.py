"""Parameter choices shared by scenario generators, so templates vary in the same ways.

Names and ports here never collide with the image's own ``webapp`` (port 8080) or with the noise
library (its service names and ports 9100-9199).
"""

import random

from faultline.bench.noise import NOISE_PORTS, NOISE_SERVICES

SERVICES = {
    "billing-api": "Billing API",
    "metrics-agent": "Metrics collection agent",
    "inventory": "Inventory service",
    "notifier": "Notification dispatcher",
    "auth-proxy": "Authentication proxy",
    "orders": "Order intake service",
    "catalog": "Product catalog",
    "ledger": "Ledger service",
}
PORTS = (3000, 5000, 8000, 8081, 8443, 9090)
APP_DIRS = ("/opt/{service}", "/srv/{service}", "/usr/local/lib/{service}")

assert not set(SERVICES) & set(NOISE_SERVICES) and "webapp" not in SERVICES
assert not set(PORTS) & set(NOISE_PORTS) and 8080 not in PORTS


def web_service(rng: random.Random) -> dict[str, str | int]:
    """The parameters of the small HTTP service most templates break."""
    service = rng.choice(sorted(SERVICES))
    return {
        "service": service,
        "description": SERVICES[service],
        "port": rng.choice(PORTS),
        "app_dir": rng.choice(APP_DIRS).format(service=service),
    }


def misspell(word: str, rng: random.Random) -> str:
    """A plausible typo of ``word``: a dropped or doubled letter, or two letters swapped."""
    while True:
        kind = rng.choice(("drop", "swap", "double"))
        i = rng.randrange(1, len(word) - 1)
        if kind == "drop":
            typo = word[:i] + word[i + 1 :]
        elif kind == "swap":
            typo = word[:i] + word[i + 1] + word[i] + word[i + 2 :]
        else:
            typo = word[:i] + word[i] + word[i:]
        # Swapping two equal letters, or around a separator, would not be a visible typo.
        if typo != word and "--" not in typo and not typo.endswith("-"):
            return typo
