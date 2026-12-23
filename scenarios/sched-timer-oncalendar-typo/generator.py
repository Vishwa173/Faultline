"""sched-timer-oncalendar-typo: a typo in OnCalendar= makes systemd refuse the timer."""

from faultline.bench.gen import Instance, instance_rng, noise_block, render

JOBS = ("report-export", "db-snapshot", "cache-purge", "log-archive")
# (intended spec, as systemd normalises it, the typo, its distinctive wrong token)
SCHEDULES = (
    ("daily", "*-*-* 00:00:00", "dialy", "dialy"),
    ("*-*-* 02:30:00", "*-*-* 02:30:00", "*-*-* 25:30:00", "25:30"),
    ("Mon..Fri *-*-* 06:00:00", "Mon..Fri *-*-* 06:00:00", "Mon..Fir *-*-* 06:00:00", "Mon..Fir"),
    ("hourly", "*-*-* *:00:00", "houlry", "houlry"),
)


def generate(seed: int) -> Instance:
    rng = instance_rng("sched-timer-oncalendar-typo", seed)
    job = rng.choice(JOBS)
    spec, normalised, bad, token = rng.choice(SCHEDULES)
    params = {
        "job": job,
        "spec": spec,
        "normalised": normalised,
        "bad_spec": bad,
        "bad_token": token,
        "state_dir": f"/var/lib/{job}",
        "noise_commands": noise_block(rng, level=rng.choice([1, 2, 3]), exclude=[job]),
    }
    return render("sched-timer-oncalendar-typo", params, seed=seed, report_rng=rng)
