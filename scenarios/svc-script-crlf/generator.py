"""svc-script-crlf: the start script was saved with Windows line endings; its shebang names
/bin/bash\r, which does not exist, so the exec fails with "No such file or directory"."""

from faultline.bench.gen import Instance, instance_rng, noise_block, render
from faultline.bench.params import web_service


def generate(seed: int) -> Instance:
    rng = instance_rng("svc-script-crlf", seed)
    params = web_service(rng)
    service = params["service"]
    params |= {
        "script": f"/usr/local/bin/{service}-start",
        "shell": rng.choice(["/bin/bash", "/bin/sh", "/usr/bin/env bash"]),
        "noise_commands": noise_block(rng, level=rng.choice([1, 2, 3]), exclude=[service]),
    }
    return render("svc-script-crlf", params, seed=seed, report_rng=rng)
