"""tls-key-mismatch: the renewed certificate was installed, but the key is still the old one."""

from faultline.bench.gen import Instance, instance_rng, noise_block, render
from faultline.bench.params import tls_service


def generate(seed: int) -> Instance:
    rng = instance_rng("tls-key-mismatch", seed)
    params = tls_service(rng)
    suffix = rng.choice(["2027", "renewed", "new"])
    params |= {
        "new_key": f"/etc/pki/tls/private/{params['service']}-{suffix}.key",
        "noise_commands": noise_block(
            rng, level=rng.choice([1, 2, 3]), exclude=[params["service"], params["probe"]]
        ),
    }
    return render("tls-key-mismatch", params, seed=seed, report_rng=rng)
