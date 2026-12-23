"""fs-data-dir-full: the service's data filesystem is full, so it cannot write its state."""

from faultline.bench.gen import Instance, instance_rng, noise_block, render
from faultline.bench.params import web_service

JUNK = ("export-full.csv", "backup.tar", "heap.hprof", "logs/app.log.1", "core.dump")


def generate(seed: int) -> Instance:
    rng = instance_rng("fs-data-dir-full", seed)
    params = web_service(rng)
    data_dir = f"/var/lib/{params['service']}"
    junk = rng.choice(JUNK)
    params |= {
        "data_dir": data_dir,
        "junk": junk,
        "junk_path": f"{data_dir}/{junk}",
        "noise_commands": noise_block(
            rng, level=rng.choice([1, 2, 3]), exclude=[params["service"]]
        ),
    }
    return render("fs-data-dir-full", params, seed=seed, report_rng=rng)
