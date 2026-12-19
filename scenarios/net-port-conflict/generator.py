"""net-port-conflict: a leftover test server holds the port the service needs."""

import random

from faultline.bench.gen import Instance, noise_block, render
from faultline.bench.params import web_service

SQUATTERS = ("{service}-debug", "legacy-{service}", "dev-preview", "load-test-stub")


def generate(seed: int) -> Instance:
    rng = random.Random(seed)
    params = web_service(rng)
    squatter = rng.choice(SQUATTERS).format(**params)
    params |= {
        "squatter": squatter,
        "squatter_cmd": f"python3 -m http.server {params['port']}",
        "noise_commands": noise_block(
            rng, level=rng.choice([1, 2, 3]), exclude=[params["service"], squatter]
        ),
    }
    return render("net-port-conflict", params, seed=seed, report_rng=rng)
