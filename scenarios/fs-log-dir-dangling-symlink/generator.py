"""fs-log-dir-dangling-symlink: the log directory is a symlink whose target a cleanup removed."""

from faultline.bench.gen import Instance, instance_rng, noise_block, render
from faultline.bench.params import web_service

TARGET_ROOTS = ("/data/logs", "/srv/logs", "/mnt/logs", "/var/storage/logs")


def generate(seed: int) -> Instance:
    rng = instance_rng("fs-log-dir-dangling-symlink", seed)
    params = web_service(rng)
    service = params["service"]
    params |= {
        "log_dir": f"/var/log/{service}",
        "log_file": f"/var/log/{service}/{service}.log",
        "target": f"{rng.choice(TARGET_ROOTS)}/{service}",
        "noise_commands": noise_block(rng, level=rng.choice([1, 2, 3]), exclude=[service]),
    }
    return render("fs-log-dir-dangling-symlink", params, seed=seed, report_rng=rng)
