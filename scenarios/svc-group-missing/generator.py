"""svc-group-missing: Group= names a group that does not exist (216/GROUP)."""

from faultline.bench.gen import Instance, instance_rng, noise_block, render
from faultline.bench.params import misspell, web_service


def generate(seed: int) -> Instance:
    rng = instance_rng("svc-group-missing", seed)
    params = web_service(rng)
    service = params["service"]
    group = f"{service}-data"
    bad = rng.choice([misspell(group, rng), f"{service}data", f"{service}-svc", "appdata"])
    params |= {
        "group": group,
        "bad_group": bad,
        "noise_commands": noise_block(rng, level=rng.choice([1, 2, 3]), exclude=[service]),
    }
    return render("svc-group-missing", params, seed=seed, report_rng=rng)
