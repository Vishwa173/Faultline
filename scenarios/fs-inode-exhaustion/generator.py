"""fs-inode-exhaustion: millions of tiny files used up every inode; df -h still shows space."""

from faultline.bench.gen import Instance, instance_rng, noise_block, render
from faultline.bench.params import web_service

CLUTTER = {"sessions": "sess_", "cache": "entry-", "spool": "msg.", "uploads/tmp": "part-"}


def generate(seed: int) -> Instance:
    rng = instance_rng("fs-inode-exhaustion", seed)
    params = web_service(rng)
    data_dir = f"/var/lib/{params['service']}"
    clutter = rng.choice(sorted(CLUTTER))
    params |= {
        "data_dir": data_dir,
        "clutter": clutter,
        "clutter_dir": f"{data_dir}/{clutter}",
        "prefix": CLUTTER[clutter],
        "noise_commands": noise_block(
            rng, level=rng.choice([1, 2, 3]), exclude=[params["service"]]
        ),
    }
    return render("fs-inode-exhaustion", params, seed=seed, report_rng=rng)
