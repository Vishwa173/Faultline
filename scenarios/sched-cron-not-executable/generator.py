"""sched-cron-not-executable: a cron job never does its work, because its script is not
executable, or because it calls a program outside cron's minimal PATH."""

from faultline.bench.gen import Instance, instance_rng, noise_block, render

JOBS = ("report-export", "db-snapshot", "cache-purge", "invoice-sync")
TOOLS = ("pgdump-wrap", "s3sync", "exportctl", "rsnap")


def generate(seed: int) -> Instance:
    rng = instance_rng("sched-cron-not-executable", seed)
    job = rng.choice(JOBS)
    variant = rng.choice(["noexec", "path"])
    params = {
        "job": job,
        "variant": variant,
        "script": f"/opt/{job}/bin/{job}.sh",
        "tool": rng.choice(TOOLS),
        "state_dir": f"/var/lib/{job}",
        "days_ago": rng.choice([2, 3, 6]),
    }
    if variant == "noexec":
        params |= {
            "cause": f"{params['script']} has mode 0644 (-rw-r--r--) and is not executable, so "
            "cron's shell fails with \"Permission denied\" every time it runs the job",
            "fact1": "executable", "fact2": "execute", "fact3": "0644", "fact4": "-rw-r--r--",
        }  # fmt: skip
    else:
        params |= {
            "cause": f"the script calls {params['tool']}, which is in /usr/local/bin, but cron "
            "runs jobs with PATH=/sbin:/bin:/usr/sbin:/usr/bin, so it fails with "
            "\"command not found\"",
            "fact1": "PATH", "fact2": "/usr/local/bin", "fact3": "command not found",
            "fact4": "not in path",
        }  # fmt: skip
    params["noise_commands"] = noise_block(
        rng, level=rng.choice([1, 2, 3]), exclude=[job, "crond"]
    )
    return render("sched-cron-not-executable", params, seed=seed, report_rng=rng)
