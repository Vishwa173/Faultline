"""dns-nsswitch-no-dns: the hosts line of nsswitch.conf lacks dns, so names fail and IPs work."""

from faultline.bench.gen import Instance, instance_rng, noise_block, render
from faultline.bench.params import site_dns, web_service


def generate(seed: int) -> Instance:
    rng = instance_rng("dns-nsswitch-no-dns", seed)
    params = web_service(rng) | site_dns(rng)
    params["hosts_line"] = rng.choice(["files myhostname", "files", "files mdns4_minimal"])
    params["noise_commands"] = noise_block(
        rng, level=rng.choice([1, 2, 3]),
        exclude=[params["service"], params["dns_service"], params["upstream"]],
    )  # fmt: skip
    return render("dns-nsswitch-no-dns", params, seed=seed, report_rng=rng)
