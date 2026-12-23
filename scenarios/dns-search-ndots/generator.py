"""dns-search-ndots: options ndots:N makes glibc try the search domain first, where an old
wildcard record answers, so a dotted short name resolves to the wrong host."""

from faultline.bench.gen import Instance, instance_rng, noise_block, render
from faultline.bench.params import site_dns, web_service


def generate(seed: int) -> Instance:
    rng = instance_rng("dns-search-ndots", seed)
    params = web_service(rng) | site_dns(rng)
    exact = f"{params['upstream']}.{rng.choice(['prod', 'svc', 'int'])}"
    params |= {
        "exact_name": exact,
        "upstream_host": exact,  # the name the service is configured with
        "ndots": rng.choice([3, 5]),
        "noise_commands": noise_block(
            rng, level=rng.choice([1, 2, 3]),
            exclude=[params["service"], params["dns_service"], params["upstream"]],
        ),
    }  # fmt: skip
    return render("dns-search-ndots", params, seed=seed, report_rng=rng)
