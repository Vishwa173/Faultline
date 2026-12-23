"""dns-local-stub-stopped: resolv.conf points at the host's local caching resolver, which a
clean-up stopped and disabled, so every lookup times out."""

from faultline.bench.gen import Instance, instance_rng, noise_block, render
from faultline.bench.params import site_dns, web_service


def generate(seed: int) -> Instance:
    rng = instance_rng("dns-local-stub-stopped", seed)
    params = web_service(rng) | site_dns(rng)
    used = {params["dns_ip"], params["upstream_ip"], params["other_ip"]}
    free = [f"127.0.0.{n}" for n in range(10, 100) if f"127.0.0.{n}" not in used]
    params |= {
        "stub": rng.choice(["stub-resolver", "local-dns-cache", "nscache"]),
        "stub_ip": rng.choice(free),
    }
    params["noise_commands"] = noise_block(
        rng, level=rng.choice([1, 2, 3]),
        exclude=[params["service"], params["dns_service"], params["upstream"], params["stub"]],
    )  # fmt: skip
    return render("dns-local-stub-stopped", params, seed=seed, report_rng=rng)
