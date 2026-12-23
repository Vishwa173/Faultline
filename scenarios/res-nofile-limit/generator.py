"""res-nofile-limit: a hardening drop-in sets LimitNOFILE= below what the service opens."""

from faultline.bench.gen import Instance, instance_rng, noise_block, render
from faultline.bench.params import web_service


def generate(seed: int) -> Instance:
    rng = instance_rng("res-nofile-limit", seed)
    params = web_service(rng)
    service = params["service"]
    params |= {
        "data_dir": f"/var/lib/{service}",
        "shards_dir": f"/var/lib/{service}/shards",
        "shards": rng.choice([300, 400, 600]),
        "limit": rng.choice([128, 200, 256]),
        "dropin": rng.choice(["hardening.conf", "limits.conf", "50-security.conf"]),
        "noise_commands": noise_block(rng, level=rng.choice([1, 2, 3]), exclude=[service]),
    }
    params["dropin_path"] = f"/etc/systemd/system/{service}.service.d/{params['dropin']}"
    return render("res-nofile-limit", params, seed=seed, report_rng=rng)
