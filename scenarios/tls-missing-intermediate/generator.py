"""tls-missing-intermediate: the renewed certificate was installed without its intermediate,
so clients that trust only the root CA cannot build a chain."""

from faultline.bench.gen import Instance, instance_rng, noise_block, render
from faultline.bench.params import tls_service


def generate(seed: int) -> Instance:
    rng = instance_rng("tls-missing-intermediate", seed)
    params = tls_service(rng)
    params["ica_name"] = f"{params['org']} Issuing CA {rng.choice(['G2', 'R3', '2026'])}"
    params["ica_cert"] = f"{params['ca_dir']}/intermediate.crt"
    params["noise_commands"] = noise_block(
        rng, level=rng.choice([1, 2, 3]), exclude=[params["service"], params["probe"]]
    )
    return render("tls-missing-intermediate", params, seed=seed, report_rng=rng)
