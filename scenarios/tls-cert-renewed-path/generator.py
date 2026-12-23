"""tls-cert-renewed-path: the renewal tool deployed the new certificate under a new file name
and its clean-up removed the old file, so the service cannot load its certificate."""

from faultline.bench.gen import Instance, instance_rng, noise_block, render
from faultline.bench.params import tls_service


def generate(seed: int) -> Instance:
    rng = instance_rng("tls-cert-renewed-path", seed)
    params = tls_service(rng)
    tls_name = params["tls_name"]
    params |= {
        "renewed_cert": rng.choice([
            f"/etc/pki/tls/certs/{tls_name}.crt",
            f"/etc/pki/tls/certs/{params['service']}-2027.crt",
            f"/etc/pki/tls/certs/{params['service']}.pem",
        ]),
        "noise_commands": noise_block(
            rng, level=rng.choice([1, 2, 3]), exclude=[params["service"], params["probe"]]
        ),
    }  # fmt: skip
    return render("tls-cert-renewed-path", params, seed=seed, report_rng=rng)
