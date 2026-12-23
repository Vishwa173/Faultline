"""tls-san-mismatch: the certificate was reissued from an old request whose subjectAltName
names the host's old name, not the name clients use."""

from faultline.bench.gen import Instance, instance_rng, noise_block, render
from faultline.bench.params import tls_service


def generate(seed: int) -> Instance:
    rng = instance_rng("tls-san-mismatch", seed)
    params = tls_service(rng)
    params["old_name"] = rng.choice([
        f"{params['service']}.{params['org'].lower()}.local",
        f"{params['service']}-old.{params['org'].lower()}.internal",
        f"app01.{params['org'].lower()}.internal",
    ])  # fmt: skip
    params["noise_commands"] = noise_block(
        rng, level=rng.choice([1, 2, 3]), exclude=[params["service"], params["probe"]]
    )
    return render("tls-san-mismatch", params, seed=seed, report_rng=rng)
