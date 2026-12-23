"""sched-timer-wrong-unit: the timer's Unit= names a service that does not exist (the job was
renamed), so the timer refuses to start and the job never runs."""

from faultline.bench.gen import Instance, instance_rng, noise_block, render

JOBS = ("db-backup", "report-export", "cache-prune", "invoice-batch")


def generate(seed: int) -> Instance:
    rng = instance_rng("sched-timer-wrong-unit", seed)
    job = rng.choice(JOBS)
    old = rng.choice([f"{job}-job", f"{job.replace('-', '_')}", f"{job}-old", f"run-{job}"])
    params = {
        "job": job,
        "old_name": old,
        "stamp": f"/var/lib/{job}/last-run",
        "noise_commands": noise_block(rng, level=rng.choice([1, 2, 3]), exclude=[job]),
    }
    return render("sched-timer-wrong-unit", params, seed=seed, report_rng=rng)
