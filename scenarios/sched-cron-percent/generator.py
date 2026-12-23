"""sched-cron-percent: an unescaped % in a crontab line ends the command early (cron turns it
into a newline), so the job fails every time with a shell syntax error."""

from faultline.bench.gen import Instance, instance_rng, noise_block, render

JOBS = ("db-export", "audit-archive", "metrics-rollup", "user-sync")


def generate(seed: int) -> Instance:
    rng = instance_rng("sched-cron-percent", seed)
    job = rng.choice(JOBS)
    fmt = rng.choice(["%F", "%Y%m%d", "%Y-%m-%d"])
    params = {
        "job": job,
        "fmt": fmt,
        "script": f"/opt/{job}/bin/{job}.sh",
        "out_dir": f"/var/backups/{job}",
        "state_dir": f"/var/lib/{job}",
        "days_ago": rng.choice([2, 4, 9]),
        "noise_commands": noise_block(rng, level=rng.choice([1, 2, 3]), exclude=[job, "crond"]),
    }
    return render("sched-cron-percent", params, seed=seed, report_rng=rng)
