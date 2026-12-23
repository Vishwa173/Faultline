"""pkg-venv-broken: the service's virtualenv interpreter is a symlink to a Python that was
removed, so its ExecStart fails with 203/EXEC."""

from faultline.bench.gen import Instance, instance_rng, noise_block, render
from faultline.bench.params import web_service


def generate(seed: int) -> Instance:
    rng = instance_rng("pkg-venv-broken", seed)
    params = web_service(rng)
    old_py = rng.choice(["python3.12", "python3.13"])
    params |= {
        "old_py": old_py,
        "old_python": f"/usr/local/bin/{old_py}",
        "venv": f"{params['app_dir']}/venv",
        "noise_commands": noise_block(
            rng, level=rng.choice([1, 2, 3]), exclude=[params["service"]]
        ),
    }
    return render("pkg-venv-broken", params, seed=seed, report_rng=rng)
