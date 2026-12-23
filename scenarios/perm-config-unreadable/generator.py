"""perm-config-unreadable: the config file was rewritten by root with mode 0600, so the service
user cannot read it."""

from faultline.bench.gen import Instance, instance_rng, noise_block, render
from faultline.bench.params import web_service


def generate(seed: int) -> Instance:
    rng = instance_rng("perm-config-unreadable", seed)
    params = web_service(rng)
    service = params["service"]
    params |= {
        "config_file": f"/etc/{service}/{service}.conf",
        "bad_mode": rng.choice(["600", "640"]),
        "tool": rng.choice(["ansible", "the config template job", "a sed -i run"]),
        "noise_commands": noise_block(rng, level=rng.choice([1, 2, 3]), exclude=[service]),
    }
    params["bad_mode_long"] = {"600": "-rw-------", "640": "-rw-r-----"}[params["bad_mode"]]
    return render("perm-config-unreadable", params, seed=seed, report_rng=rng)
