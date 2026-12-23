"""perm-parent-dir-noexec: a parent directory lost its execute bit for others, so the service
user cannot reach the app below it, although the app file itself is readable."""

from faultline.bench.gen import Instance, instance_rng, noise_block, render
from faultline.bench.params import web_service

MODES = (("0750", "drwxr-x---"), ("0754", "drwxr-xr--"), ("0700", "drwx------"))


def generate(seed: int) -> Instance:
    rng = instance_rng("perm-parent-dir-noexec", seed)
    params = web_service(rng)
    mode, mode_sym = rng.choice(MODES)
    release = rng.choice(["current", "releases/2026.12.1", "releases/v4.2"])
    params |= {
        "release_dir": f"{params['app_dir']}/{release}",
        "bad_mode": mode,
        "bad_mode_short": mode[1:],
        "bad_mode_sym": mode_sym,
        "noise_commands": noise_block(
            rng, level=rng.choice([1, 2, 3]), exclude=[params["service"]]
        ),
    }
    return render("perm-parent-dir-noexec", params, seed=seed, report_rng=rng)
