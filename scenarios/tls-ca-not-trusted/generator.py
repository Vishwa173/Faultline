"""tls-ca-not-trusted: the private CA was copied into a directory the system trust store does
not read (or update-ca-trust was never run), so a client using the system trust fails."""

from faultline.bench.gen import Instance, instance_rng, noise_block, render
from faultline.bench.params import tls_service


def generate(seed: int) -> Instance:
    rng = instance_rng("tls-ca-not-trusted", seed)
    params = tls_service(rng)
    params["client"] = rng.choice(["invoice-sync", "report-uploader", "ledger-export"])
    params["variant"] = rng.choice(["wrong-dir", "wrong-dir", "no-update"])
    params["ca_copy"] = {
        "wrong-dir": rng.choice(["/etc/pki/tls/certs", "/usr/local/share/ca-certificates"]),
        "no-update": "/etc/pki/ca-trust/source/anchors",
    }[params["variant"]] + f"/{params['org'].lower()}-ca.crt"
    params["noise_commands"] = noise_block(
        rng, level=rng.choice([1, 2, 3]), exclude=[params["service"], params["client"]]
    )
    return render("tls-ca-not-trusted", params, seed=seed, report_rng=rng)
