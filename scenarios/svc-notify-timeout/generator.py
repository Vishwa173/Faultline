"""svc-notify-timeout: a unit expects a readiness notification that its app never sends."""

from faultline.bench.gen import Instance, instance_rng, noise_block, render
from faultline.bench.params import web_service


def generate(seed: int) -> Instance:
    rng = instance_rng("svc-notify-timeout", seed)
    params = web_service(rng)
    params |= {
        "timeout_s": rng.choice([3, 4, 5]),
        "fixed_type": rng.choice(["simple", "exec"]),
        "noise_commands": noise_block(
            rng, level=rng.choice([1, 2, 3]), exclude=[params["service"]]
        ),
    }
    return render("svc-notify-timeout", params, seed=seed, report_rng=rng)
