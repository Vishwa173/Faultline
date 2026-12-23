"""perm-ssh-key-modes: sshd refuses a user's key because a file or directory on its path is
group-writable (StrictModes)."""

from faultline.bench.gen import Instance, instance_rng, noise_block, render

USERS = ("deploy", "ci-runner", "backup", "ansible", "release")
# (path under the home directory, bad mode, the mode as ls shows it)
TARGETS = (
    (".ssh/authorized_keys", "0664", "-rw-rw-r--"),
    (".ssh/authorized_keys", "0660", "-rw-rw----"),
    (".ssh", "0775", "drwxrwxr-x"),
    (".ssh", "0770", "drwxrwx---"),
)


def generate(seed: int) -> Instance:
    rng = instance_rng("perm-ssh-key-modes", seed)
    user = rng.choice(USERS)
    rel, mode, mode_sym = rng.choice(TARGETS)
    good = "0600" if rel.endswith("authorized_keys") else "0700"
    params = {
        "user": user,
        "home": f"/home/{user}",
        "target": f"/home/{user}/{rel}",
        "bad_mode": mode,
        "bad_mode_short": mode[1:],
        "bad_mode_sym": mode_sym,
        "good_mode": good,
        "noise_commands": noise_block(rng, level=rng.choice([1, 2, 3]), exclude=[user, "sshd"]),
    }
    return render("perm-ssh-key-modes", params, seed=seed, report_rng=rng)
