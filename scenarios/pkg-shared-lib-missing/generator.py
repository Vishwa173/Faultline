"""pkg-shared-lib-missing: a shared library was deleted by hand; the service's Python module
that links to it can no longer be imported."""

from faultline.bench.gen import Instance, instance_rng, noise_block, render
from faultline.bench.params import web_service


def generate(seed: int) -> Instance:
    rng = instance_rng("pkg-shared-lib-missing", seed)
    params = web_service(rng)
    service = params["service"]
    params |= {
        "data_dir": f"/var/lib/{service}",
        "gdbm_store": f"/var/lib/{service}/index.gdbm",
        "noise_commands": noise_block(rng, level=rng.choice([1, 2, 3]), exclude=[service]),
    }
    return render("pkg-shared-lib-missing", params, seed=seed, report_rng=rng)
