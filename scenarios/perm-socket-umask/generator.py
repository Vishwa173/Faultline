"""perm-socket-umask: UMask=0077 in the server's unit makes its Unix socket unusable for the
client, which is in the server's group."""

from faultline.bench.gen import Instance, instance_rng, noise_block, render
from faultline.bench.params import web_service

CLIENTS = ("web-frontend", "api-gateway", "report-worker")


def generate(seed: int) -> Instance:
    rng = instance_rng("perm-socket-umask", seed)
    params = web_service(rng)
    service = params["service"]
    params |= {
        "client": rng.choice(CLIENTS),
        "sock": f"/run/{service}/{service}.sock",
        "umask": rng.choice(["0077", "0027"]),
        "noise_commands": noise_block(rng, level=rng.choice([1, 2, 3]), exclude=[service]),
    }
    params["sock_mode"] = {"0077": "srwx------", "0027": "srwxr-x---"}[params["umask"]]
    return render("perm-socket-umask", params, seed=seed, report_rng=rng)
