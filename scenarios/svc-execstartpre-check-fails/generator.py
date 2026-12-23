"""svc-execstartpre-check-fails: the unit's ExecStartPre= config check rejects a value, so the
app itself never starts."""

from faultline.bench.gen import Instance, instance_rng, noise_block, render
from faultline.bench.params import web_service

# (setting, good value, bad value, what the checker says)
CHECKS = (
    ("workers", "4", "0", "workers must be between 1 and 64"),
    ("workers", "4", "four", "workers must be a whole number"),
    ("timeout_seconds", "30", "-5", "timeout_seconds must be positive"),
    ("log_level", "info", "verbose", "log_level must be one of debug, info, warning, error"),
)


def generate(seed: int) -> Instance:
    rng = instance_rng("svc-execstartpre-check-fails", seed)
    params = web_service(rng)
    service = params["service"]
    setting, good, bad, message = rng.choice(CHECKS)
    params |= {
        "config_file": f"/etc/{service}/{service}.conf",
        "checker": f"/usr/local/bin/{service}-checkconf",
        "setting": setting,
        "good": good,
        "bad": bad,
        "message": message,
        "noise_commands": noise_block(rng, level=rng.choice([1, 2, 3]), exclude=[service]),
    }
    return render("svc-execstartpre-check-fails", params, seed=seed, report_rng=rng)
