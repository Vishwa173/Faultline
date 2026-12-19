"""Noise library tests: deterministic, valid shell, and never touching what a scenario uses."""

import random
import re
import shlex
import shutil
import subprocess

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from faultline.bench.noise import LEVELS, NOISE_PORTS, NOISE_SERVICES, noise_block, service_commands

needs_bash = pytest.mark.skipif(shutil.which("bash") is None, reason="bash is not installed")


def bash_parses(script: str) -> bool:
    return subprocess.run(["bash", "-n"], input=script, text=True).returncode == 0


def started_services(script: str) -> list[str]:
    return re.findall(r"^systemctl enable --now (\S+)\.service$", script, re.MULTILINE)


def test_same_seed_gives_identical_noise():
    a = noise_block(random.Random(7), level=3)
    b = noise_block(random.Random(7), level=3)
    assert a == b


def test_different_seeds_give_different_noise():
    blocks = {noise_block(random.Random(seed), level=2) for seed in range(20)}
    assert len(blocks) == 20


def test_levels_add_services_and_volume():
    for seed in range(10):
        counts = [noise_block(random.Random(seed), level).count("\nlogger ") for level in LEVELS]
        services = [len(started_services(noise_block(random.Random(seed), lvl))) for lvl in LEVELS]
        assert counts[0] < counts[2]
        assert services == [0, 1, 2]


def test_unknown_level_is_rejected():
    with pytest.raises(ValueError, match="noise level"):
        noise_block(random.Random(0), level=4)


def test_excluded_names_are_never_used():
    taken = NOISE_SERVICES[:-2]
    for seed in range(30):
        script = noise_block(random.Random(seed), level=3, exclude=taken)
        assert set(started_services(script)) <= set(NOISE_SERVICES[-2:])
        assert not any(f"-t {name} " in script for name in taken)


def test_noise_ports_are_enforced():
    with pytest.raises(ValueError, match="outside"):
        service_commands("cache-warmer", 8080)


def test_every_resolved_error_is_followed_by_its_recovery():
    for seed in range(30):
        lines = noise_block(random.Random(seed), level=3).splitlines()
        errors = [i for i, line in enumerate(lines) if "-p daemon.err" in line]
        assert len(errors) == 2
        for i in errors:
            tag = lines[i].split()[2]
            assert any(f"-t {tag} -p daemon.info" in line for line in lines[i + 1 :])


@needs_bash
@settings(max_examples=200, deadline=None)
@given(seed=st.integers(min_value=0, max_value=2**32), level=st.sampled_from(LEVELS))
def test_noise_is_valid_shell_and_stays_in_its_lane(seed, level):
    script = noise_block(random.Random(seed), level, exclude=["billing-api"])
    assert bash_parses(script)
    assert "billing-api" not in script
    ports = [int(p) for p in re.findall(r"http\.server (\d+)", script)]
    assert all(port in NOISE_PORTS for port in ports)
    # Every line is one whole command running a fixed, harmless program; anything else would be
    # a change in what noise can do to the system.
    for line in script.splitlines():
        if line.startswith("#"):
            continue
        argv = shlex.split(line)
        assert argv[0] in {"install", "printf", "systemctl", "logger"}, line
        if argv[0] == "systemctl":
            assert argv[1] in {"daemon-reload", "enable"}, line
        if argv[0] == "printf":
            assert argv[-2] == ">" and argv[-1].startswith("/etc/systemd/system/"), line
