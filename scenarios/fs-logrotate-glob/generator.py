"""fs-logrotate-glob: the logrotate rule's path pattern matches no file, so the log is never
rotated and its filesystem slowly fills up."""

from faultline.bench.gen import Instance, instance_rng, noise_block, render
from faultline.bench.params import web_service


def generate(seed: int) -> Instance:
    rng = instance_rng("fs-logrotate-glob", seed)
    params = web_service(rng)
    service = params["service"]
    log_dir = f"/var/log/{service}"
    bad = rng.choice([
        (f"{log_dir}/*.logs", "*.logs"),
        (f"{log_dir}/{service}.log.*", f"{service}.log.*"),
        (f"/var/log/{service}s/*.log", f"/var/log/{service}s/"),
        (f"{log_dir}/*.txt", "*.txt"),
    ])  # fmt: skip
    params |= {
        "log_dir": log_dir,
        "log_file": f"{log_dir}/{service}.log",
        "bad_glob": bad[0],
        "bad_token": bad[1],
        "noise_commands": noise_block(rng, level=rng.choice([1, 2, 3]), exclude=[service]),
    }
    return render("fs-logrotate-glob", params, seed=seed, report_rng=rng)
