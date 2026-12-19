"""svc-daemon-reload-missing: a unit file changed on disk, but systemd still runs the old one."""

from faultline.bench.gen import Instance, instance_rng, noise_block, render
from faultline.bench.params import PORTS, web_service


def generate(seed: int) -> Instance:
    rng = instance_rng("svc-daemon-reload-missing", seed)
    params = web_service(rng)
    old_port, new_port = rng.sample(PORTS, 2)
    params |= {
        "port": new_port,
        "old_port": old_port,
        "new_port": new_port,
        "noise_commands": noise_block(
            rng, level=rng.choice([1, 2, 3]), exclude=[params["service"]]
        ),
    }
    return render("svc-daemon-reload-missing", params, seed=seed, report_rng=rng)
