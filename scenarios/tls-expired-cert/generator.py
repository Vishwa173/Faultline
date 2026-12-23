"""tls-expired-cert: the server certificate expired; clients fail the TLS handshake."""

from faultline.bench.gen import Instance, instance_rng, noise_block, render
from faultline.bench.params import tls_service


def generate(seed: int) -> Instance:
    rng = instance_rng("tls-expired-cert", seed)
    params = tls_service(rng)
    params |= {
        "expired_days_ago": rng.choice([1, 3, 12, 40]),
        "noise_commands": noise_block(
            rng, level=rng.choice([1, 2, 3]), exclude=[params["service"], params["probe"]]
        ),
    }
    return render("tls-expired-cert", params, seed=seed, report_rng=rng)
