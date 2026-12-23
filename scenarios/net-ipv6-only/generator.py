"""net-ipv6-only: the service binds IPv6 with dual stack turned off; IPv4 clients fail."""

from faultline.bench.gen import Instance, instance_rng, noise_block, render
from faultline.bench.params import web_service


def generate(seed: int) -> Instance:
    rng = instance_rng("net-ipv6-only", seed)
    params = web_service(rng)
    service = params["service"]
    params |= {
        "config_file": f"/etc/{service}/{service}.conf",
        "noise_commands": noise_block(rng, level=rng.choice([1, 2, 3]), exclude=[service]),
    }
    return render("net-ipv6-only", params, seed=seed, report_rng=rng)
