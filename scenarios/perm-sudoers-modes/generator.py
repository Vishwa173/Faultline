"""perm-sudoers-modes: a file in /etc/sudoers.d has unsafe ownership or mode, so sudo ignores
it and the user loses the rights it grants."""

from faultline.bench.gen import Instance, instance_rng, noise_block, render
from faultline.bench.params import SERVICES

USERS = ("deploy", "oncall", "release", "ops-bot")


def generate(seed: int) -> Instance:
    rng = instance_rng("perm-sudoers-modes", seed)
    user = rng.choice(USERS)
    variant = rng.choice(["world-writable", "owner"])
    params = {
        "user": user,
        "service": rng.choice(sorted(SERVICES)),
        "variant": variant,
        "file": f"/etc/sudoers.d/{rng.choice([user, '90-' + user, 'ops'])}",
    }
    if variant == "world-writable":
        params |= {"cause": "mode 0666: it is world-writable",
                   "fact1": "0666", "fact2": "world-writable", "fact3": "world writable",
                   "fact4": "-rw-rw-rw-"}  # fmt: skip
    else:
        params |= {"cause": f"owned by {user} instead of root",
                   "fact1": f"owned by {user}", "fact2": "owner", "fact3": "ownership",
                   "fact4": "should be 0"}  # fmt: skip
    params["noise_commands"] = noise_block(
        rng, level=rng.choice([1, 2, 3]), exclude=[user, params["service"]]
    )
    return render("perm-sudoers-modes", params, seed=seed, report_rng=rng)
