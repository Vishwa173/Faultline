"""res-memoryhigh-slow: MemoryHigh= below the service's working set throttles it so hard that
its start-up cache warm-up never finishes; it runs but never serves."""

from faultline.bench.gen import Instance, instance_rng, noise_block, render
from faultline.bench.params import web_service


def generate(seed: int) -> Instance:
    rng = instance_rng("res-memoryhigh-slow", seed)
    params = web_service(rng)
    params |= {
        "cache_mb": rng.choice([96, 128, 160]),
        "memory_high": rng.choice(["32M", "48M"]),
        "noise_commands": noise_block(
            rng, level=rng.choice([1, 2, 3]), exclude=[params["service"]]
        ),
    }
    return render("res-memoryhigh-slow", params, seed=seed, report_rng=rng)
