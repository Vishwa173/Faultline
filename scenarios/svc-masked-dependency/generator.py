"""svc-masked-dependency: a required unit was masked, so the service can never start."""

from faultline.bench.gen import Instance, instance_rng, noise_block, render
from faultline.bench.params import PORTS, web_service

DEPENDENCIES = {
    "session-store": "Session store",
    "queue-broker": "Message queue broker",
    "config-sync": "Configuration sync daemon",
    "{service}-db": "{description} database",
}


def generate(seed: int) -> Instance:
    rng = instance_rng("svc-masked-dependency", seed)
    params = web_service(rng)
    dep_name = rng.choice(sorted(DEPENDENCIES))
    params |= {
        "dep": dep_name.format(**params),
        "dep_description": DEPENDENCIES[dep_name].format(**params),
        "dep_port": rng.choice([p for p in PORTS if p != params["port"]]),
    }
    params["noise_commands"] = noise_block(
        rng, level=rng.choice([1, 2, 3]), exclude=[params["service"], params["dep"]]
    )
    return render("svc-masked-dependency", params, seed=seed, report_rng=rng)
