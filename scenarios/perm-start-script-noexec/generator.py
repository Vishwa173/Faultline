"""perm-start-script-noexec: the wrapper script in ExecStart was copied without its x bit."""

import random

from faultline.bench.gen import Instance, noise_block, render
from faultline.bench.params import web_service


def generate(seed: int) -> Instance:
    rng = random.Random(seed)
    params = web_service(rng)
    name = rng.choice(["{s}-start", "run-{s}", "{s}.sh"]).format(s=params["service"])
    folder = rng.choice(["/usr/local/bin", "/usr/local/sbin", "{app_dir}/bin"]).format(**params)
    params |= {
        "script_name": name,
        "script_dir": folder,
        "script": f"{folder}/{name}",
        "bad_mode": rng.choice(["0644", "0640", "0600"]),
        "noise_commands": noise_block(
            rng, level=rng.choice([1, 2, 3]), exclude=[params["service"]]
        ),
    }
    return render("perm-start-script-noexec", params, seed=seed, report_rng=rng)
