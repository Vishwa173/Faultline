"""fs-tmp-noexec: /tmp is mounted noexec, and the service runs a helper it unpacks into /tmp."""

from faultline.bench.gen import Instance, instance_rng, noise_block, render
from faultline.bench.params import web_service


def generate(seed: int) -> Instance:
    rng = instance_rng("fs-tmp-noexec", seed)
    params = web_service(rng)
    params |= {
        "tmp_helper": rng.choice(["warmup.sh", "prefetch.sh", "migrate.sh"]),
        "noise_commands": noise_block(
            rng, level=rng.choice([1, 2, 3]), exclude=[params["service"]]
        ),
    }
    return render("fs-tmp-noexec", params, seed=seed, report_rng=rng)
