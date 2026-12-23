"""Scenario templates and their rendering into seeded instances.

A template describes one fault type with parameters; an instance is a template rendered with one
seed: a concrete service name, path, typo, user report and set of noise. Each template is a folder
under ``scenarios/``:

    scenarios/<id>/
      template.yaml          metadata, user reports and ground truth, with {placeholders}
      generator.py           optional: ``generate(seed) -> Instance``; picks the parameters
      inject.sh.j2           breaks the system; runs as root inside a fresh sandbox
      healthcheck.sh.j2      exits 0 iff the system is healthy; run as root, never seen by the agent
      reference_fix.sh.j2    a known-good fix, used by the scenario self-tests
      invariants.yaml        what any fix must leave true (see graders/invariants.py)

Scripts can include shared pieces from ``scenarios/_lib/``, e.g. ``{% include "_lib/app.py.j2" %}``.

A ``(template, seed)`` pair always renders to the same instance, byte for byte: seeds are the unit
of reproducibility, and every trace records both. Run ``python -m faultline.bench.gen ID --seed N``
to print one instance.
"""

import argparse
import contextlib
import contextvars
import hashlib
import importlib.util
import random
import shlex
import sys
from collections.abc import Iterator
from functools import cache
from pathlib import Path
from types import ModuleType
from typing import Any, Literal

import jinja2
import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from faultline.bench.graders.invariants import Invariants
from faultline.bench.noise import noise_block
from faultline.executors import ExecutorError
from faultline.executors.podman import DEFAULT_IMAGE, SandboxSpec, TmpfsVolume
from faultline.executors.replay import ReplayExecutor, load_recording
from faultline.schema import FaultCategory

__all__ = [
    "Instance",
    "TemplateError",
    "generate",
    "instance_rng",
    "list_templates",
    "noise_block",
    "render",
    "sandbox_spec",
]

SCENARIOS_DIR = Path(__file__).resolve().parents[3] / "scenarios"

# A scenario's category is one a diagnosis can name, or log-replay: recorded logs of a fault that
# a container cannot reproduce, graded on the root cause alone.
Category = Literal[FaultCategory, "log-replay"]
Difficulty = Literal["easy", "medium", "hard"]
# dev is not a split of templates: it is the train templates rendered with unseen seeds.
Split = Literal["train", "test"]

_SCRIPTS = ("inject", "healthcheck", "reference_fix")

# The folder generate() is rendering from, so that a template's generator.py can call
# render(template_id, ...) without knowing where its folder is.
_scenarios_dir: contextvars.ContextVar[Path] = contextvars.ContextVar(
    "scenarios_dir", default=SCENARIOS_DIR
)


class TemplateError(Exception):
    """A template is malformed, or cannot be rendered with the given parameters."""


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class GroundTruth(_Strict):
    root_cause: str = Field(min_length=1)
    # The rule grader requires every group to match, by any one of its aliases.
    key_facts: list[list[str]] = Field(min_length=1)
    # Plausible but wrong causes: naming one as the root cause fails the run.
    distractors: list[str] = []

    @field_validator("key_facts")
    @classmethod
    def _groups_not_empty(cls, groups: list[list[str]]) -> list[list[str]]:
        if any(not group or not all(alias.strip() for alias in group) for group in groups):
            raise ValueError("every key_facts group needs at least one non-empty alias")
        return groups


class Grading(_Strict):
    verify_fix: bool = True
    max_steps: int = Field(default=15, ge=1)
    # The unit the user cares about. When a fix leaves the system unhealthy, the harness restarts
    # this unit once and checks again, to tell "right fix, never restarted" from "wrong fix".
    restart_unit: str | None = None


class Tmpfs(_Strict):
    """A small filesystem of its own at ``path`` (``{placeholders}`` allowed), for faults that
    fill a filesystem: the sandbox's own disk is the host's and cannot be filled safely."""

    path: str = Field(pattern=r"^/")
    size: str = Field(pattern=r"^[0-9]+[km]$")
    inodes: int | None = Field(default=None, ge=16)
    noexec: bool = False

    @model_validator(mode="after")
    def _noexec_has_no_inode_limit(self) -> "Tmpfs":
        if self.noexec and self.inodes is not None:
            raise ValueError("a noexec tmpfs cannot have an inode limit")
        return self


class Replay(_Strict):
    """A log-replay scenario: logs recorded on a real machine, served by ReplayExecutor."""

    # The recording's folder, inside the template's folder.
    recording: str = "recording"
    # Regular expressions that must match what the agent can see (journal messages, files,
    # captured command output): the self-test's check that the evidence survived sanitising.
    must_show: list[str] = Field(min_length=1)


class TemplateMeta(_Strict):
    """The contents of ``template.yaml``."""

    id: str = Field(pattern=r"^[a-z0-9]+(-[a-z0-9]+)*$")
    title: str
    category: Category
    difficulty: Difficulty
    split: Split
    image: str = DEFAULT_IMAGE
    tmpfs: list[Tmpfs] = []
    # Further categories a diagnosis may name, where the fault honestly belongs to more than one
    # area (a MemoryMax= OOM is both a resources and a systemd problem).
    also_accepted_categories: list[FaultCategory] = []
    user_reports: list[str] = Field(min_length=1)
    ground_truth: GroundTruth
    grading: Grading = Grading()
    tags: list[str] = []
    replay: Replay | None = None

    @model_validator(mode="after")
    def _replay_is_graded_on_root_cause_only(self) -> "TemplateMeta":
        if self.replay and (self.category != "log-replay" or self.grading.verify_fix):
            raise ValueError("a replay template has category log-replay and verify_fix: false")
        if self.category == "log-replay" and not self.replay:
            raise ValueError("a log-replay template needs a replay: section")
        return self


class Instance(_Strict):
    """One rendered scenario: everything the harness and graders need, and nothing random."""

    template_id: str
    seed: int
    title: str
    category: Category
    difficulty: Difficulty
    split: Split
    image: str
    user_report: str
    ground_truth: GroundTruth
    grading: Grading
    tags: list[str]
    accepted_categories: list[str] = []
    params: dict[str, str | int]
    inject: str
    healthcheck: str | None = None
    reference_fix: str | None = None
    invariants: Invariants = Invariants()
    tmpfs: list[Tmpfs] = []
    # For log replay: the recording ("<template>/<folder>", under the scenarios folder), the
    # SHA-256 of its contents, and the patterns its evidence must show.
    replay: str | None = None
    replay_digest: str | None = None
    must_show: list[str] = []

    @property
    def digest(self) -> str:
        """SHA-256 of the whole instance: equal digests mean identical scenarios.

        A field added after results exist is left out while it has its default value, so adding
        it does not make every earlier result stale.
        """
        later = {
            name
            for name in _ADDED_LATER
            if getattr(self, name) == type(self).model_fields[name].default
        }
        return hashlib.sha256(self.model_dump_json(exclude=later).encode()).hexdigest()


# Instance fields added after the first results were recorded (see Instance.digest).
_ADDED_LATER = ("tmpfs", "replay", "replay_digest", "must_show")


def sandbox_spec(inst: Instance) -> SandboxSpec:
    """How to create the sandbox for ``inst``."""
    return SandboxSpec(
        image=inst.image,
        tmpfs=tuple(TmpfsVolume(t.path, t.size, t.inodes, t.noexec) for t in inst.tmpfs),
    )


def replay_executor(inst: Instance, scenarios_dir: Path | None = None) -> ReplayExecutor:
    """The executor that serves ``inst``'s recording."""
    if inst.replay is None:
        raise TemplateError(f"{inst.template_id} is not a log-replay scenario")
    recording = load_recording((scenarios_dir or _scenarios_dir.get()) / inst.replay)
    if recording.digest != inst.replay_digest:
        raise TemplateError(f"{inst.replay} changed since the instance was generated")
    return ReplayExecutor(recording)


def list_templates(scenarios_dir: Path | None = None) -> list[str]:
    """IDs of every template folder, sorted."""
    root = scenarios_dir or _scenarios_dir.get()
    return sorted(p.parent.name for p in root.glob("*/template.yaml"))


def load_template(template_id: str, scenarios_dir: Path | None = None) -> TemplateMeta:
    folder = (scenarios_dir or _scenarios_dir.get()) / template_id
    path = folder / "template.yaml"
    try:
        raw = yaml.safe_load(path.read_text())
    except FileNotFoundError:
        raise TemplateError(f"no template {template_id!r} (looked for {path})") from None
    except yaml.YAMLError as e:
        raise TemplateError(f"{path}: invalid YAML: {e}") from None
    try:
        meta = TemplateMeta.model_validate(raw)
    except ValidationError as e:
        raise TemplateError(f"{path}: {e}") from None
    if meta.id != template_id:
        raise TemplateError(f"{path}: id {meta.id!r} does not match its folder {template_id!r}")
    if meta.replay is None and not (folder / "inject.sh.j2").is_file():
        raise TemplateError(f"{folder}: inject.sh.j2 is missing")
    return meta


def _fill(text: str, params: dict[str, Any], where: str) -> str:
    """Substitute ``{name}`` placeholders, failing loudly on an unknown name."""
    try:
        return text.format_map(params)
    except KeyError as e:
        raise TemplateError(f"{where}: unknown placeholder {{{e.args[0]}}}") from None
    except (ValueError, IndexError) as e:
        raise TemplateError(f"{where}: bad placeholder syntax in {text!r}: {e}") from None


@cache
def _jinja(folder: Path) -> jinja2.Environment:
    env = jinja2.Environment(
        # The template's own folder first, then the scenarios folder for shared "_lib/..." files.
        loader=jinja2.FileSystemLoader([folder, folder.parent]),
        # A missing parameter must fail the render, not silently become an empty string.
        undefined=jinja2.StrictUndefined,
        keep_trailing_newline=True,
        autoescape=False,
    )
    # {{ value | sh }} quotes a value for the shell; use it for anything that is not a fixed word.
    env.filters["sh"] = lambda value: shlex.quote(str(value))
    return env


def render(
    template_id: str, params: dict[str, Any], seed: int, report_rng: random.Random
) -> Instance:
    """Render a template with chosen parameters; called by a template's ``generate``."""
    root = _scenarios_dir.get()
    meta = load_template(template_id, root)
    folder = root / template_id
    where = f"{template_id}/template.yaml"

    report = report_rng.choice(meta.user_reports)
    gt = meta.ground_truth
    ground_truth = GroundTruth(
        root_cause=" ".join(_fill(gt.root_cause, params, where).split()),
        key_facts=[[_fill(a, params, where) for a in group] for group in gt.key_facts],
        distractors=[_fill(d, params, where) for d in gt.distractors],
    )
    # Unused reports are checked too, so a broken one cannot hide until a rare seed picks it.
    for text in meta.user_reports:
        _fill(text, params, where)

    env = _jinja(folder)
    scripts: dict[str, str | None] = {}
    for name in _SCRIPTS:
        filename = f"{name}.sh.j2"
        if not (folder / filename).is_file():
            scripts[name] = None
            continue
        try:
            scripts[name] = env.get_template(filename).render(**params)
        except jinja2.TemplateError as e:
            raise TemplateError(f"{template_id}/{filename}: {e}") from None

    return Instance(
        invariants=_load_invariants(folder, params),
        template_id=template_id,
        seed=seed,
        title=meta.title,
        category=meta.category,
        difficulty=meta.difficulty,
        split=meta.split,
        image=meta.image,
        user_report=_fill(report, params, where),
        ground_truth=ground_truth,
        grading=meta.grading.model_copy(
            update={"restart_unit": _fill(meta.grading.restart_unit, params, where)}
            if meta.grading.restart_unit
            else {}
        ),
        accepted_categories=[meta.category, *meta.also_accepted_categories],
        tags=meta.tags,
        params=params,
        inject=scripts["inject"] or "",
        healthcheck=scripts["healthcheck"],
        reference_fix=scripts["reference_fix"],
        tmpfs=[t.model_copy(update={"path": _fill(t.path, params, where)}) for t in meta.tmpfs],
        **_replay_fields(meta, folder),
    )


def _replay_fields(meta: TemplateMeta, folder: Path) -> dict[str, Any]:
    if meta.replay is None:
        return {}
    try:
        recording = load_recording(folder / meta.replay.recording)
    except ExecutorError as e:
        raise TemplateError(str(e)) from None
    return {
        "replay": f"{folder.name}/{meta.replay.recording}",
        "replay_digest": recording.digest,
        "must_show": meta.replay.must_show,
    }


def _load_invariants(folder: Path, params: dict[str, Any]) -> Invariants:
    path = folder / "invariants.yaml"
    if not path.is_file():
        return Invariants()
    where = f"{folder.name}/invariants.yaml"
    try:
        raw = yaml.safe_load(path.read_text()) or {}
        inv = Invariants.model_validate(raw)
    except (yaml.YAMLError, ValidationError) as e:
        raise TemplateError(f"{where}: {e}") from None
    return Invariants(**{key: [_fill(v, params, where) for v in values] for key, values in inv})


def instance_rng(template_id: str, seed: int) -> random.Random:
    """The random source of one instance; every generator draws only from it.

    The template ID is mixed in so templates vary independently: from ``Random(seed)`` alone,
    seed 1 of every template would pick the same service name and port. A string seed is
    hashed with SHA-512, so the result is the same on every machine and Python run.
    """
    return random.Random(f"{template_id}:{seed}")


def _default_generate(template_id: str, seed: int) -> Instance:
    """For a template without generator.py: no parameters, only noise."""
    rng = instance_rng(template_id, seed)
    params = {"noise_commands": noise_block(rng, level=rng.choice((1, 2, 3)))}
    return render(template_id, params, seed=seed, report_rng=rng)


@cache
def _generator_module(path: Path) -> ModuleType:
    name = "faultline_scenario_" + path.parent.name.replace("-", "_")
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise TemplateError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not callable(getattr(module, "generate", None)):
        raise TemplateError(f"{path} has no generate(seed) function")
    return module


@contextlib.contextmanager
def _rendering_from(root: Path) -> Iterator[None]:
    token = _scenarios_dir.set(root)
    try:
        yield
    finally:
        _scenarios_dir.reset(token)


def generate(template_id: str, seed: int, scenarios_dir: Path | None = None) -> Instance:
    """Render ``template_id`` with ``seed``. The same pair always gives the same instance."""
    root = scenarios_dir or _scenarios_dir.get()
    load_template(template_id, root)
    generator = root / template_id / "generator.py"
    with _rendering_from(root):
        if not generator.is_file():
            return _default_generate(template_id, seed)
        instance = _generator_module(generator).generate(seed)
    if not isinstance(instance, Instance):
        raise TemplateError(f"{generator}: generate() must return an Instance")
    if (instance.template_id, instance.seed) != (template_id, seed):
        raise TemplateError(
            f"{generator}: generate({seed}) rendered {instance.template_id!r} seed {instance.seed}"
        )
    return instance


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Print one rendered scenario instance.")
    parser.add_argument("template", nargs="?", help="template ID; omit to list templates")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--json", action="store_true", help="print the instance as JSON")
    args = parser.parse_args(argv)
    if not args.template:
        print("\n".join(list_templates()))
        return 0
    try:
        inst = generate(args.template, args.seed)
    except TemplateError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    if args.json:
        print(inst.model_dump_json(indent=2))
        return 0
    print(f"# {inst.template_id} seed={inst.seed} [{inst.category}/{inst.difficulty}/{inst.split}]")
    print(f"# digest {inst.digest[:16]}")
    print(f"\nUSER REPORT: {inst.user_report}")
    print(f"ROOT CAUSE:  {inst.ground_truth.root_cause}")
    print(f"KEY FACTS:   {inst.ground_truth.key_facts}")
    print(f"\n--- inject.sh ---\n{inst.inject}", end="")
    return 0


if __name__ == "__main__":
    # Run as a script, this file is ``__main__``, a second copy of the module whose Instance class
    # differs from the one generators import; the imported module's main() avoids that mismatch.
    from faultline.bench.gen import main as _main

    raise SystemExit(_main())
