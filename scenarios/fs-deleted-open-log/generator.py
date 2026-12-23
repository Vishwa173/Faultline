"""fs-deleted-open-log: a deleted log file is still held open by a log shipper, so its space is
never freed; df says full, du finds almost nothing."""

from faultline.bench.gen import Instance, instance_rng, noise_block, render
from faultline.bench.params import web_service

SHIPPERS = ("log-forwarder", "log-shipper", "logtail-agent")


def generate(seed: int) -> Instance:
    rng = instance_rng("fs-deleted-open-log", seed)
    params = web_service(rng)
    service = params["service"]
    params |= {
        "log_dir": f"/var/log/{service}",
        "log_file": f"/var/log/{service}/{service}.log",
        "old_log": f"/var/log/{service}/{service}.log.{rng.choice([1, 2, 7])}",
        "shipper": rng.choice(SHIPPERS),
        "noise_commands": noise_block(rng, level=rng.choice([1, 2, 3]), exclude=[service]),
    }
    return render("fs-deleted-open-log", params, seed=seed, report_rng=rng)
