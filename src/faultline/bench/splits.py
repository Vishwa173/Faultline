"""The frozen train/dev/test splits (``bench/splits.yaml``) and the checks that enforce them.

Templates carry their split in ``template.yaml``; the manifest repeats the test list so that
moving a template between splits takes two edits and fails a test until both agree. Seeds are
split too: train configs may only use train seeds, so a training run can never touch a dev
instance, and dev and test configs may only use their frozen seeds.
"""

from functools import cache
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, ValidationError, field_validator

from faultline.bench.gen import list_templates, load_template
from faultline.bench.selftest import parse_seeds

SPLITS_FILE = Path(__file__).resolve().parents[3] / "bench" / "splits.yaml"

ConfigSplit = Literal["train", "dev", "test"]


class SplitError(ValueError):
    """A config or a template disagrees with the frozen splits."""


class _Seeds(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    seeds: str

    @field_validator("seeds")
    @classmethod
    def _parses(cls, v: str) -> str:
        parse_seeds(v)
        return v

    @property
    def seed_set(self) -> frozenset[int]:
        return frozenset(parse_seeds(self.seeds))


class _Test(_Seeds):
    trials: int
    templates: list[str]


class Splits(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    train: _Seeds
    dev: _Seeds
    test: _Test

    def template_split(self, split: ConfigSplit) -> Literal["train", "test"]:
        """The template split a config split draws from: dev uses the train templates."""
        return "test" if split == "test" else "train"

    def check_seeds(self, split: ConfigSplit, seeds: list[int]) -> None:
        allowed = getattr(self, split).seed_set
        outside = sorted(set(seeds) - allowed)
        if outside:
            shown = ", ".join(map(str, outside[:5])) + (" ..." if len(outside) > 5 else "")
            raise SplitError(
                f"seeds {shown} are not {split} seeds (bench/splits.yaml: "
                f"{getattr(self, split).seeds})"
            )


def load(path: Path | None = None) -> Splits:
    return _load(path or SPLITS_FILE)


@cache
def _load(path: Path) -> Splits:
    try:
        splits = Splits.model_validate(yaml.safe_load(path.read_text()))
    except (OSError, yaml.YAMLError, ValidationError, ValueError) as e:
        raise SplitError(f"{path}: {e}") from None
    ranges = [splits.train.seed_set, splits.dev.seed_set, splits.test.seed_set]
    for i, a in enumerate(ranges):
        for b in ranges[i + 1 :]:
            if a & b:
                raise SplitError(f"{path}: the seed ranges overlap")
    return splits


def check_templates(splits: Splits, scenarios_dir: Path | None = None) -> None:
    """Every template's ``split:`` must agree with the manifest's test list."""
    declared = {
        tid
        for tid in list_templates(scenarios_dir)
        if load_template(tid, scenarios_dir).split == "test"
    }
    listed = set(splits.test.templates)
    problems = []
    if missing := sorted(listed - set(list_templates(scenarios_dir))):
        problems.append(f"no such templates: {', '.join(missing)}")
    if only_yaml := sorted(declared - listed):
        problems.append(f"test in template.yaml but not in splits.yaml: {', '.join(only_yaml)}")
    if only_manifest := sorted(listed - declared - set(missing)):
        problems.append(f"test in splits.yaml but not in template.yaml: {', '.join(only_manifest)}")
    if problems:
        raise SplitError("; ".join(problems))


__all__ = ["ConfigSplit", "SplitError", "Splits", "check_templates", "load"]
