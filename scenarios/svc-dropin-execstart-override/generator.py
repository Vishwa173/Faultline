"""svc-dropin-execstart-override: a forgotten drop-in replaces ExecStart= with an old port."""

from faultline.bench.gen import Instance, instance_rng, noise_block, render
from faultline.bench.params import PORTS, web_service

DROPINS = ("override.conf", "10-debug.conf", "50-migration.conf", "local.conf")


def generate(seed: int) -> Instance:
    rng = instance_rng("svc-dropin-execstart-override", seed)
    params = web_service(rng)
    params |= {
        "old_port": rng.choice([p for p in PORTS if p != params["port"]]),
        "dropin": rng.choice(DROPINS),
        "noise_commands": noise_block(
            rng, level=rng.choice([1, 2, 3]), exclude=[params["service"]]
        ),
    }
    params["dropin_path"] = f"/etc/systemd/system/{params['service']}.service.d/{params['dropin']}"
    return render("svc-dropin-execstart-override", params, seed=seed, report_rng=rng)
