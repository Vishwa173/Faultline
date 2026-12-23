"""dns-dead-nameserver: /etc/resolv.conf points at a nameserver that no longer answers."""

from faultline.bench.gen import Instance, instance_rng, noise_block, render
from faultline.bench.params import site_dns, web_service


def generate(seed: int) -> Instance:
    rng = instance_rng("dns-dead-nameserver", seed)
    params = web_service(rng) | site_dns(rng)
    params["noise_commands"] = noise_block(
        rng, level=rng.choice([1, 2, 3]),
        exclude=[params["service"], params["dns_service"], params["upstream"]],
    )  # fmt: skip
    return render("dns-dead-nameserver", params, seed=seed, report_rng=rng)
