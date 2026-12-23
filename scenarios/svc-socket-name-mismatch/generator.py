"""svc-socket-name-mismatch: socket activation, but the .socket and .service names differ and the
socket has no Service=, so systemd refuses to listen."""

from faultline.bench.gen import Instance, instance_rng, noise_block, render
from faultline.bench.params import web_service


def generate(seed: int) -> Instance:
    rng = instance_rng("svc-socket-name-mismatch", seed)
    params = web_service(rng)
    service = params["service"]
    params |= {
        "daemon": rng.choice([f"{service}d", f"{service}-server", f"{service}-worker"]),
        "socket_activated": 1,
        "noise_commands": noise_block(rng, level=rng.choice([1, 2, 3]), exclude=[service]),
    }
    return render("svc-socket-name-mismatch", params, seed=seed, report_rng=rng)
