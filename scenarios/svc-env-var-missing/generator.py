"""svc-env-var-missing: the app needs a variable its EnvironmentFile no longer defines."""

from faultline.bench.gen import Instance, instance_rng, noise_block, render
from faultline.bench.params import misspell, web_service

VARIABLES = {
    "DATABASE_URL": "postgresql://db.internal:5432/{service}",
    "UPSTREAM_URL": "http://gateway.internal:8000/v1",
    "QUEUE_URL": "amqp://mq.internal:5672/{service}",
    "STORAGE_PATH": "/var/lib/{service}/objects",
}
OTHER_SETTINGS = ["LOG_LEVEL=info", "WORKERS=4", "TZ=UTC", "REQUEST_TIMEOUT=30"]


def generate(seed: int) -> Instance:
    rng = instance_rng("svc-env-var-missing", seed)
    params = web_service(rng)
    var = rng.choice(sorted(VARIABLES))
    value = VARIABLES[var].format(**params)
    kind = rng.choice(["typo", "commented", "lowercase"])
    if kind == "typo":
        bad_line = f"{misspell(var, rng)}={value}"
    elif kind == "commented":
        bad_line = f"#{var}={value}"
    else:
        bad_line = f"{var.lower()}={value}"
    others = rng.sample(OTHER_SETTINGS, 2)
    lines = [*others, bad_line]
    rng.shuffle(lines)
    params |= {
        "env_var": var,
        "good_line": f"{var}={value}",
        "bad_line": bad_line,
        "env_file": f"/etc/{params['service']}/{params['service']}.env",
        "env_lines": "\n".join(lines),
        # The other settings must survive the fix: rewriting the file with only the variable
        # makes the app start but loses its configuration.
        "kept_setting_0": others[0],
        "kept_setting_1": others[1],
        "noise_commands": noise_block(
            rng, level=rng.choice([1, 2, 3]), exclude=[params["service"]]
        ),
    }
    return render("svc-env-var-missing", params, seed=seed, report_rng=rng)
