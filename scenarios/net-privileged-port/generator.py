"""net-privileged-port: the service, running as an unprivileged user, is moved to a port below
1024 and cannot bind it."""

from faultline.bench.gen import Instance, instance_rng, noise_block, render
from faultline.bench.params import web_service


def generate(seed: int) -> Instance:
    rng = instance_rng("net-privileged-port", seed)
    params = web_service(rng)
    service = params["service"]
    params |= {
        "old_port": params["port"],
        "port": rng.choice([80, 443, 636, 873]),
        "config_file": f"/etc/{service}/{service}.conf",
        "noise_commands": noise_block(rng, level=rng.choice([1, 2, 3]), exclude=[service]),
    }
    return render("net-privileged-port", params, seed=seed, report_rng=rng)
