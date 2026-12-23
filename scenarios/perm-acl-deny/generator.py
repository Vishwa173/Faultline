"""perm-acl-deny: a POSIX ACL entry denies the service user, although the mode bits allow it."""

from faultline.bench.gen import Instance, instance_rng, noise_block, render
from faultline.bench.params import web_service


def generate(seed: int) -> Instance:
    rng = instance_rng("perm-acl-deny", seed)
    params = web_service(rng)
    service = params["service"]
    config_dir = f"/etc/{service}"
    config_file = f"{config_dir}/{service}.conf"
    on_dir = rng.random() < 0.4
    params |= {
        "config_file": config_file,
        "config_dir": config_dir,
        "target": config_dir if on_dir else config_file,
        "acl_mode": rng.choice(["---", "-w-"]),
        "noise_commands": noise_block(rng, level=rng.choice([1, 2, 3]), exclude=[service]),
    }
    return render("perm-acl-deny", params, seed=seed, report_rng=rng)
