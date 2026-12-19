"""res-oom-memorymax: a memory limit below the app's start-up footprint gets it OOM-killed."""

from faultline.bench.gen import Instance, instance_rng, noise_block, render
from faultline.bench.params import web_service


def generate(seed: int) -> Instance:
    rng = instance_rng("res-oom-memorymax", seed)
    params = web_service(rng)
    params |= {
        "cache_mb": rng.choice([96, 128, 160]),
        "limit_mb": rng.choice([32, 48, 64]),
        # Room for the cache plus the interpreter, and well inside the sandbox's 512 MB.
        "fixed_limit_mb": 256,
        "noise_commands": noise_block(rng, level=rng.choice([1, 2]), exclude=[params["service"]]),
    }
    return render("res-oom-memorymax", params, seed=seed, report_rng=rng)
