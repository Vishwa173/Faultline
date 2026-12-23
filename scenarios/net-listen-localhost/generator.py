"""net-listen-localhost: the service listens on loopback only, so other machines can't reach it."""

from faultline.bench.gen import Instance, instance_rng, noise_block, render
from faultline.bench.params import web_service


def generate(seed: int) -> Instance:
    rng = instance_rng("net-listen-localhost", seed)
    params = web_service(rng)
    service = params["service"]
    params |= {
        "config_file": f"/etc/{service}/{service}.conf",
        "bind": rng.choice(["127.0.0.1", "localhost"]),
        "noise_commands": noise_block(rng, level=rng.choice([1, 2, 3]), exclude=[service]),
    }
    return render("net-listen-localhost", params, seed=seed, report_rng=rng)
