"""svc-execstart-typo: a service whose ExecStart names a misspelt or misplaced interpreter."""

import random

from faultline.bench.gen import Instance, instance_rng, noise_block, render
from faultline.bench.params import web_service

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
    rng = instance_rng("svc-execstart-typo", seed)
    params = web_service(rng)
    bad_path, bad_token = typo(GOOD_PATH, rng)
    params |= {
        "good_path": GOOD_PATH,
        "bad_path": bad_path,
        "bad_token": bad_token,
        "noise_commands": noise_block(
            rng, level=rng.choice([1, 2, 3]), exclude=[params["service"]]
        ),
    }
    return render("svc-execstart-typo", params, seed=seed, report_rng=rng)
