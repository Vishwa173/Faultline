"""perm-data-dir-owner: data restored as root, so the service user can no longer write it."""

import random

from faultline.bench.gen import Instance, noise_block, render
from faultline.bench.params import web_service


def generate(seed: int) -> Instance:
    rng = random.Random(seed)
    params = web_service(rng)
    service = params["service"]
    data_dir = rng.choice(["/var/lib/{s}", "/srv/{s}-data", "/var/opt/{s}"]).format(s=service)
    # Either the whole tree was restored as root, or only the logs folder was recreated as root.
    whole_tree = rng.random() < 0.5
    params |= {
        "user": rng.choice(["{s}", "svc-{s}"]).format(s=service),
        "data_dir": data_dir,
        "bad_path": data_dir if whole_tree else f"{data_dir}/logs",
        "chown_target": data_dir if whole_tree else f"{data_dir}/logs",
        "recursive": "-R " if whole_tree else "",
        "noise_commands": noise_block(rng, level=rng.choice([1, 2, 3]), exclude=[service]),
    }
    return render("perm-data-dir-owner", params, seed=seed, report_rng=rng)
