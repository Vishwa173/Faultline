"""svc-workdir-missing: WorkingDirectory= names a directory that does not exist (200/CHDIR)."""

from faultline.bench.gen import Instance, instance_rng, noise_block, render
from faultline.bench.params import web_service


def generate(seed: int) -> Instance:
    rng = instance_rng("svc-workdir-missing", seed)
    params = web_service(rng)
    app_dir = params["app_dir"]
    bad = rng.choice([f"{app_dir}/curent", f"{app_dir}/releases/2026.11.3", f"{app_dir}/live"])
    params |= {
        "work_dir": f"{app_dir}/current",
        "bad_dir": bad,
        "workdir_settings": "VERSION",
        "noise_commands": noise_block(
            rng, level=rng.choice([1, 2, 3]), exclude=[params["service"]]
        ),
    }
    return render("svc-workdir-missing", params, seed=seed, report_rng=rng)
