"""svc-user-missing: the unit runs as a misspelt user, so systemd cannot start it (217/USER)."""

from faultline.bench.gen import Instance, instance_rng, noise_block, render
from faultline.bench.params import misspell, web_service


def generate(seed: int) -> Instance:
    rng = instance_rng("svc-user-missing", seed)
    params = web_service(rng)
    user = rng.choice(["{service}", "svc-{service}", "{service}d"]).format(**params)
    params |= {
        "user": user,
        "bad_user": misspell(user, rng),
        "data_dir": f"/var/lib/{params['service']}",
        "noise_commands": noise_block(
            rng, level=rng.choice([1, 2, 3]), exclude=[params["service"]]
        ),
    }
    return render("svc-user-missing", params, seed=seed, report_rng=rng)
