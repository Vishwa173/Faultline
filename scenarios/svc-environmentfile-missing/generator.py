"""svc-environmentfile-missing: EnvironmentFile= names a file that does not exist (it was
moved), and without a "-" prefix that stops the start."""

from faultline.bench.gen import Instance, instance_rng, noise_block, render
from faultline.bench.params import web_service


def generate(seed: int) -> Instance:
    rng = instance_rng("svc-environmentfile-missing", seed)
    params = web_service(rng)
    service = params["service"]
    old, new = rng.choice([
        (f"/etc/sysconfig/{service}", f"/etc/{service}/{service}.env"),
        (f"/etc/default/{service}", f"/etc/sysconfig/{service}"),
        (f"/etc/{service}/env", f"/etc/{service}/{service}.env"),
    ])  # fmt: skip
    params |= {
        "env_file": old,
        "moved_to": new,
        "noise_commands": noise_block(rng, level=rng.choice([1, 2, 3]), exclude=[service]),
    }
    return render("svc-environmentfile-missing", params, seed=seed, report_rng=rng)
