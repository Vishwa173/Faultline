"""svc-missing-ordering: the service Wants= its local database but has no After=, so at boot
both start together and the service gives up before the database is ready."""

from faultline.bench.gen import Instance, instance_rng, noise_block, render
from faultline.bench.params import web_service

DATABASES = {"postgres-local": 5432, "redis-local": 6379, "keydb": 6380, "{service}-db": 5433}


def generate(seed: int) -> Instance:
    rng = instance_rng("svc-missing-ordering", seed)
    params = web_service(rng)
    name = rng.choice(sorted(DATABASES))
    db = name.format(**params)
    params |= {
        "db": db,
        "db_port": DATABASES[name],
        "upstream_host": "127.0.0.1",
        "upstream_port": DATABASES[name],
        "db_delay": rng.choice([2, 3]),
        "noise_commands": noise_block(
            rng, level=rng.choice([1, 2, 3]), exclude=[params["service"], db]
        ),
    }
    return render("svc-missing-ordering", params, seed=seed, report_rng=rng)
