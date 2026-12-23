"""Scenario template loading and rendering, with throwaway templates and the real catalogue."""

import hashlib
import re
import shutil
import subprocess
import textwrap
from pathlib import Path

import pytest

from faultline.bench.gen import (
    Instance,
    TemplateError,
    generate,
    list_templates,
    main,
    sandbox_spec,
)
from faultline.bench.graders.rules import alias_text
from faultline.bench.noise import NOISE_PORTS, NOISE_SERVICES

needs_bash = pytest.mark.skipif(shutil.which("bash") is None, reason="bash is not installed")

TEMPLATE_YAML = """\
id: {id}
title: "demo: a file is missing"
category: filesystem
difficulty: easy
split: train
user_reports:
  - "{{service}} is broken"
ground_truth:
  root_cause: >
    {{path}} is missing
  key_facts:
    - ["{{path}}"]
"""

GENERATOR = """\
import random
from faultline.bench.gen import render

def generate(seed):
    rng = random.Random(seed)
    params = {{"service": rng.choice(["a", "b", "c", "d"]), "path": f"/srv/{{seed}}",
              "noise_commands": ""}}
    return render("{id}", params, seed=seed, report_rng=rng)
"""


def make_template(root: Path, tid: str = "demo-missing-file", **files: str) -> Path:
    folder = root / tid
    folder.mkdir(parents=True)
    defaults = {
        "template.yaml": TEMPLATE_YAML.format(id=tid),
        "generator.py": GENERATOR.format(id=tid),
        "inject.sh.j2": "rm -f {{ path | sh }}\n{{ noise_commands }}",
    }
    for name, text in {**defaults, **files}.items():
        if text is not None:
            (folder / name).write_text(textwrap.dedent(text))
    return folder


def test_a_template_renders_from_its_generator(tmp_path):
    make_template(tmp_path)
    inst = generate("demo-missing-file", 5, tmp_path)
    assert isinstance(inst, Instance)
    assert inst.ground_truth.root_cause == "/srv/5 is missing"
    assert inst.ground_truth.key_facts == [["/srv/5"]]
    assert inst.inject.startswith("rm -f /srv/5\n")
    assert (inst.template_id, inst.seed, inst.split, inst.category) == (
        "demo-missing-file", 5, "train", "filesystem",
    )  # fmt: skip
    assert inst.healthcheck is None and inst.reference_fix is None


def test_optional_scripts_are_rendered_when_present(tmp_path):
    make_template(
        tmp_path,
        **{"healthcheck.sh.j2": "test -e {{ path }}\n", "reference_fix.sh.j2": "touch {{ path }}"},
    )
    inst = generate("demo-missing-file", 1, tmp_path)
    assert (inst.healthcheck, inst.reference_fix) == ("test -e /srv/1\n", "touch /srv/1")


def test_the_sh_filter_quotes_for_the_shell(tmp_path):
    make_template(
        tmp_path,
        **{"generator.py": GENERATOR.format(id="demo-missing-file").replace(
            'f"/srv/{seed}"', '"/srv/it\'s here; rm -rf /"'
        )},
    )  # fmt: skip
    inst = generate("demo-missing-file", 0, tmp_path)
    assert inst.inject.startswith("rm -f '/srv/it'\"'\"'s here; rm -rf /'\n")


def test_a_template_without_generator_gets_only_noise(tmp_path):
    make_template(
        tmp_path,
        **{
            "generator.py": None,
            "template.yaml": TEMPLATE_YAML.format(id="demo-missing-file")
            .replace("{service}", "someone")
            .replace("{path}", "/srv/data"),
            "inject.sh.j2": "rm -f /srv/data\n{{ noise_commands }}",
        },
    )
    inst = generate("demo-missing-file", 3, tmp_path)
    assert inst.inject.startswith("rm -f /srv/data\n# noise\n")
    assert inst == generate("demo-missing-file", 3, tmp_path)


def test_same_seed_is_identical_and_seeds_differ(tmp_path):
    make_template(tmp_path)
    a, b = generate("demo-missing-file", 9, tmp_path), generate("demo-missing-file", 9, tmp_path)
    assert a == b and a.digest == b.digest
    assert a.digest != generate("demo-missing-file", 10, tmp_path).digest


@pytest.mark.parametrize(
    ("files", "message"),
    [
        ({"template.yaml": "id: [unclosed"}, "invalid YAML"),
        ({"template.yaml": TEMPLATE_YAML.format(id="other-id")}, "does not match its folder"),
        ({"template.yaml": TEMPLATE_YAML.format(id="demo-missing-file") + "colour: red\n"},
         "colour"),
        ({"template.yaml": TEMPLATE_YAML.format(id="demo-missing-file").replace(
            "split: train", "split: dev")}, "split"),
        ({"template.yaml": TEMPLATE_YAML.format(id="demo-missing-file").replace(
            "category: filesystem", "category: plumbing")}, "category"),
        ({"template.yaml": TEMPLATE_YAML.format(id="demo-missing-file").replace(
            '["{path}"]', "[]")}, "key_facts"),
        ({"inject.sh.j2": None}, "inject.sh.j2 is missing"),
        ({"template.yaml": TEMPLATE_YAML.format(id="demo-missing-file").replace(
            "is broken", "is broken on {host}")}, "unknown placeholder {host}"),
        ({"inject.sh.j2": "rm -f {{ paht }}"}, "'paht' is undefined"),
        ({"generator.py": "def make(seed): ..."}, "no generate"),
        ({"generator.py": "def generate(seed): return None"}, "must return an Instance"),
    ],
)  # fmt: skip
def test_malformed_templates_fail_loudly(tmp_path, files, message):
    make_template(tmp_path, **files)
    with pytest.raises(TemplateError, match=message):
        generate("demo-missing-file", 0, tmp_path)


def test_a_generator_must_render_its_own_template_and_seed(tmp_path):
    make_template(tmp_path, "demo-a")
    make_template(tmp_path, "demo-b", **{"generator.py": GENERATOR.format(id="demo-a")})
    with pytest.raises(TemplateError, match="rendered 'demo-a'"):
        generate("demo-b", 0, tmp_path)


def test_unknown_template(tmp_path):
    with pytest.raises(TemplateError, match="no template 'nope'"):
        generate("nope", 0, tmp_path)


def test_invariants_are_rendered_with_the_parameters(tmp_path):
    make_template(tmp_path, **{"invariants.yaml": "unchanged: ['{path}/app.py']\n"})
    inst = generate("demo-missing-file", 4, tmp_path)
    assert inst.invariants.unchanged == ["/srv/4/app.py"]
    assert inst.invariants.may_stop == []


@pytest.mark.parametrize(
    ("text", "message"),
    [("unchanged: ['{nope}']\n", "unknown placeholder {nope}"), ("keep: []\n", "keep")],
)
def test_bad_invariants_fail_loudly(tmp_path, text, message):
    make_template(tmp_path, **{"invariants.yaml": text})
    with pytest.raises(TemplateError, match=message):
        generate("demo-missing-file", 0, tmp_path)


def test_list_templates(tmp_path):
    make_template(tmp_path, "demo-b")
    make_template(tmp_path, "demo-a")
    (tmp_path / "not-a-template").mkdir()
    assert list_templates(tmp_path) == ["demo-a", "demo-b"]


# --- the real catalogue -------------------------------------------------------------------------

SEEDS = range(50)


CATALOGUE = list_templates()


def test_the_catalogue_has_the_first_ten_templates():
    assert len(CATALOGUE) >= 10


@needs_bash
@pytest.mark.parametrize("tid", CATALOGUE)
def test_catalogue_templates_are_complete_and_valid_shell(tid):
    for seed in range(10):
        inst = generate(tid, seed)
        assert inst.template_id == tid and inst.seed == seed
        assert inst.healthcheck and inst.reference_fix, "every template needs both scripts"
        assert inst.invariants.unchanged, "every template protects at least its app files"
        for script in (inst.inject, inst.healthcheck, inst.reference_fix):
            assert subprocess.run(["bash", "-n"], input=script, text=True).returncode == 0
        assert generate(tid, seed).digest == inst.digest


@pytest.mark.parametrize("tid", CATALOGUE)
def test_catalogue_reports_never_name_the_cause(tid):
    for seed in SEEDS:
        inst = generate(tid, seed)
        report = inst.user_report.lower()
        for group in inst.ground_truth.key_facts:
            for alias in group:
                assert alias_text(alias).lower() not in report, (seed, alias, inst.user_report)


@pytest.mark.parametrize("tid", CATALOGUE)
def test_catalogue_seeds_really_vary_the_scenario(tid):
    # Instances that differ only in noise teach nothing new, so the noise is left out here.
    variants = {
        tuple(sorted((k, v) for k, v in generate(tid, s).params.items() if k != "noise_commands"))
        for s in SEEDS
    }
    assert len(variants) >= 15, f"{tid}: only {len(variants)} distinct instances in 50 seeds"


@pytest.mark.parametrize("tid", CATALOGUE)
def test_catalogue_names_and_ports_do_not_collide(tid):
    for seed in SEEDS:
        p = generate(tid, seed).params
        for key in ("service", "job", "user", "db", "upstream", "dns_service", "daemon"):
            if key in p:
                assert p[key] != "webapp" and p[key] not in NOISE_SERVICES, (key, p[key])
        if "port" in p:
            assert p["port"] != 8080 and p["port"] not in NOISE_PORTS


@needs_bash
def test_execstart_typo_breaks_the_execstart_line():
    for seed in SEEDS:
        inst = generate("svc-execstart-typo", seed)
        p = inst.params
        assert p["bad_path"] != p["good_path"]
        assert f"ExecStart={p['bad_path']} " in inst.inject
        assert f"ExecStart={p['bad_path']} " in inst.reference_fix


def test_cli_prints_an_instance_and_lists_templates(capsys):
    assert main(["svc-execstart-typo", "--seed", "3"]) == 0
    out = capsys.readouterr().out
    assert "USER REPORT:" in out and "--- inject.sh ---" in out
    assert main([]) == 0
    assert "svc-execstart-typo" in capsys.readouterr().out
    assert main(["nope"]) == 1


def test_templates_vary_independently_at_the_same_seed():
    # With Random(seed) alone, seed s of every template drew the same service and port, so
    # results across templates would be correlated by seed.
    for seed in range(5):
        services = {_subject(generate(tid, seed).params) for tid in CATALOGUE}
        assert len(services) >= 4, (seed, services)


def _subject(params: dict) -> str:
    """The thing a scenario is about: its service, or its job or user when it has none."""
    return str(params.get("service") or params.get("job") or params.get("user"))


# Units from the base image that a scenario may name as the one to restart.
IMAGE_UNITS = {"sshd.service", "crond.service"}


@pytest.mark.parametrize("tid", CATALOGUE)
def test_catalogue_templates_name_the_unit_to_restart(tid):
    for seed in SEEDS[:3]:
        inst = generate(tid, seed)
        unit = inst.grading.restart_unit
        assert unit, "every catalogue template names the unit the user cares about"
        assert unit in IMAGE_UNITS or f"/etc/systemd/system/{unit}" in inst.inject, unit
        assert inst.category in inst.accepted_categories


def test_tmpfs_is_rendered_and_left_out_of_the_digest_when_empty(tmp_path):
    yaml_text = TEMPLATE_YAML.format(id="demo-missing-file")
    yaml_text += "tmpfs:\n  - {path: '/var/lib/{service}', size: 2m, inodes: 64}\n"
    make_template(tmp_path, **{"template.yaml": yaml_text})
    inst = generate("demo-missing-file", 0, tmp_path)
    service = inst.params["service"]
    assert [(t.path, t.size, t.inodes) for t in inst.tmpfs] == [(f"/var/lib/{service}", "2m", 64)]
    assert sandbox_spec(inst).tmpfs[0].options() == "size=2m,nr_inodes=64"
    # An instance without tmpfs hashes as it did before the field existed.
    plain = inst.model_copy(update={"tmpfs": []})
    old_dump = plain.model_dump_json(exclude={"tmpfs", "replay", "replay_digest", "must_show"})
    assert plain.digest == hashlib.sha256(old_dump.encode()).hexdigest()
    assert inst.digest != plain.digest


@pytest.mark.parametrize("tid", CATALOGUE)
def test_catalogue_heredocs_are_quoted(tid):
    # An unquoted heredoc runs $(...) and backticks in its body. The injection template's
    # message once held `rm -rf ...` and deleted the data directory during the inject.
    for seed in SEEDS[:3]:
        inst = generate(tid, seed)
        for script in (inst.inject, inst.healthcheck or "", inst.reference_fix or ""):
            unquoted = re.findall(r"<<-?\s*([A-Za-z_]+)\b", script)
            assert not unquoted, f"unquoted heredoc(s) {unquoted}: write <<'{unquoted[0]}'"
