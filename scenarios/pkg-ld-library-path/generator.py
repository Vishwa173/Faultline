"""pkg-ld-library-path: LD_LIBRARY_PATH in the service's EnvironmentFile puts a vendor tool's
incompatible libgdbm first, so the service's gdbm module fails to load."""

from faultline.bench.gen import Instance, instance_rng, noise_block, render
from faultline.bench.params import web_service


def generate(seed: int) -> Instance:
    rng = instance_rng("pkg-ld-library-path", seed)
    params = web_service(rng)
    service = params["service"]
    params |= {
        "gdbm_store": f"/var/lib/{service}/index.gdbm",
        "env_file": f"/etc/sysconfig/{service}",
        "legacy_lib": rng.choice(
            ["/opt/legacy/lib", "/opt/vendor-backup/lib", "/usr/local/legacy/lib64"]
        ),
        "vendor": rng.choice(["the vendor backup agent", "the legacy reporting tool"]),
        "noise_commands": noise_block(rng, level=rng.choice([1, 2, 3]), exclude=[service]),
    }
    return render("pkg-ld-library-path", params, seed=seed, report_rng=rng)
