"""res-tasksmax: a hardening drop-in sets TasksMax= below the worker threads the service needs."""

from faultline.bench.gen import Instance, instance_rng, noise_block, render
from faultline.bench.params import web_service


def generate(seed: int) -> Instance:
    rng = instance_rng("res-tasksmax", seed)
    params = web_service(rng)
    params |= {
        "workers": rng.choice([24, 32, 48]),
        "tasks_max": rng.choice([8, 12, 16]),
        "noise_commands": noise_block(
            rng, level=rng.choice([1, 2, 3]), exclude=[params["service"]]
        ),
    }
    return render("res-tasksmax", params, seed=seed, report_rng=rng)
