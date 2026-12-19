"""svc-execstart-typo: a service whose ExecStart names a misspelt or misplaced interpreter."""

import random

from faultline.bench.gen import Instance, noise_block, render

# "webapp" is taken by the image's own service, and 8080 is its port.
SERVICES = {
    "billing-api": "Billing API",
    "metrics-agent": "Metrics collection agent",
    "inventory": "Inventory service",
    "notifier": "Notification dispatcher",
    "auth-proxy": "Authentication proxy",
    "orders": "Order intake service",
}
PORTS = (8000, 8081, 5000, 9090, 3000)
APP_DIRS = ("/opt/{service}", "/srv/{service}", "/usr/local/lib/{service}")
GOOD_PATH = "/usr/bin/python3"


def typo(path: str, rng: random.Random) -> tuple[str, str]:
    """A plausible wrong path, and the token that identifies it in a diagnosis."""
    folder, base = path.rsplit("/", 1)
    kind = rng.choice(["drop", "swap", "dir"])
    if kind == "drop":  # python3 -> pythn3
        i = rng.randrange(1, len(base) - 1)
        bad = base[:i] + base[i + 1 :]
    elif kind == "swap":  # python3 -> pyhton3
        i = rng.randrange(1, len(base) - 2)
        bad = base[:i] + base[i + 1] + base[i] + base[i + 2 :]
    else:  # the right name in a plausible wrong directory
        wrong = "/usr/local/bin" if folder == "/usr/bin" else "/usr/bin"
        return f"{wrong}/{base}", f"{wrong}/{base}"
    return f"{folder}/{bad}", bad


def generate(seed: int) -> Instance:
    rng = random.Random(seed)
    service = rng.choice(sorted(SERVICES))
    bad_path, bad_token = typo(GOOD_PATH, rng)
    params = {
        "service": service,
        "description": SERVICES[service],
        "port": rng.choice(PORTS),
        "app_dir": rng.choice(APP_DIRS).format(service=service),
        "good_path": GOOD_PATH,
        "bad_path": bad_path,
        "bad_token": bad_token,
        "noise_commands": noise_block(rng, level=rng.choice([1, 2, 3]), exclude=[service]),
    }
    return render("svc-execstart-typo", params, seed=seed, report_rng=rng)
