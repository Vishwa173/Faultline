"""time-cron-timezone: the server runs in UTC, but the job's schedule was written in the office's
local time, so it fires hours off."""

from faultline.bench.gen import Instance, instance_rng, noise_block, render

JOBS = ("sales-report", "payroll-export", "stock-sync", "daily-digest")
# Zones without daylight saving time, so one fixed offset is right all year.
OFFICES = (
    ("Asia/Kolkata", "Bengaluru", "IST"),
    ("Asia/Tokyo", "Tokyo", "JST"),
    ("Asia/Singapore", "Singapore", "SGT"),
    ("America/Sao_Paulo", "Sao Paulo", "BRT"),
)


def generate(seed: int) -> Instance:
    rng = instance_rng("time-cron-timezone", seed)
    job = rng.choice(JOBS)
    tz, city, abbrev = rng.choice(OFFICES)
    params = {
        "job": job,
        "tz": tz,
        "city": city,
        "abbrev": abbrev,
        "hour": rng.choice([5, 6]),
        "minute": rng.choice([0, 15, 30]),
        "script": f"/opt/{job}/bin/{job}.sh",
        "state_dir": f"/var/lib/{job}",
        "noise_commands": noise_block(rng, level=rng.choice([1, 2, 3]), exclude=[job, "crond"]),
    }
    params["local_time"] = f"{params['hour']:02d}:{params['minute']:02d}"
    return render("time-cron-timezone", params, seed=seed, report_rng=rng)
