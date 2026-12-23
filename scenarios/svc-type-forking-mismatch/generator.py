"""svc-type-forking-mismatch: Type=forking for a program that stays in the foreground; systemd
waits for a fork that never comes and kills it when the start times out."""

from faultline.bench.gen import Instance, instance_rng, noise_block, render
from faultline.bench.params import web_service


def generate(seed: int) -> Instance:
    rng = instance_rng("svc-type-forking-mismatch", seed)
    params = web_service(rng)
    params |= {
        "timeout": rng.choice([5, 8, 10]),
        "noise_commands": noise_block(
            rng, level=rng.choice([1, 2, 3]), exclude=[params["service"]]
        ),
    }
    return render("svc-type-forking-mismatch", params, seed=seed, report_rng=rng)
