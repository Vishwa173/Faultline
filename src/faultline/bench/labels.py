"""Hand labels, and agreement between the human, the LLM judge and the rule grader.

A hand label is a person's verdict on one trial: did the diagnosis name the right root cause?
Labels are the reference the judge is measured against, so they are made blind: the labeller
sees the trace, the ground truth and the diagnosis, never a grader's verdict.

Labels live in ``bench/labels/<config>.jsonl`` and are committed: they cost human time and
cannot be regenerated. Each records the instance digest and the root-cause text it was given
for, so it stays meaningful after the run files in ``runs/`` (not committed) are gone. Appending
a second label for the same trial replaces the first.
"""

import random
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel

from faultline.bench.graders.judge import Judgement, Verdict
from faultline.bench.harness import TrialResult
from faultline.bench.stats import cohens_kappa, percent_agreement

LABELS_DIR = Path("bench/labels")

Key = tuple[str, int, int]  # template, seed, trial


class Label(BaseModel):
    config: str
    template_id: str
    seed: int
    trial: int
    instance_digest: str
    verdict: Verdict
    note: str = ""
    root_cause: str | None  # the diagnosis text the label was given for
    labelled_at: str = ""

    @property
    def key(self) -> Key:
        return (self.template_id, self.seed, self.trial)


def key_of(r: TrialResult | Judgement) -> Key:
    return (r.template_id, r.seed, r.trial)


def labels_path(config: str) -> Path:
    return LABELS_DIR / f"{config}.jsonl"


def load_labels(path: Path) -> dict[Key, Label]:
    """Labels by trial; for a trial labelled twice, the later label wins."""
    if not path.exists():
        return {}
    labels: dict[Key, Label] = {}
    for line in path.read_text().splitlines():
        if line.strip():
            label = Label.model_validate_json(line)
            labels[label.key] = label
    return labels


def append_label(path: Path, label: Label) -> None:
    if not label.labelled_at:
        label = label.model_copy(update={"labelled_at": datetime.now(UTC).isoformat()})
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(label.model_dump_json() + "\n")


def pick_unlabelled(
    results: Iterable[TrialResult], labels: Mapping[Key, Label], n: int, seed: int = 0
) -> list[TrialResult]:
    """Up to ``n`` unlabelled trials, spread across templates, in a fixed random order.

    A trial whose label was made for a different instance digest (the trial was rerun after
    its template changed) counts as unlabelled.

    Trials are shuffled with ``seed``, then taken round-robin by template, so the first labels
    cover as many templates as possible instead of the alphabetically first ones.
    """

    def labelled(r: TrialResult) -> bool:
        lab = labels.get(key_of(r))
        return lab is not None and lab.instance_digest == r.instance_digest

    pool = [r for r in results if not labelled(r)]
    random.Random(seed).shuffle(pool)
    by_template: dict[str, list[TrialResult]] = {}
    for r in pool:
        by_template.setdefault(r.template_id, []).append(r)
    queues = list(by_template.values())
    picked: list[TrialResult] = []
    while len(picked) < n and any(queues):
        for q in queues:
            if q and len(picked) < n:
                picked.append(q.pop(0))
    return picked


def _row(name: str, a: list[bool], b: list[bool]) -> str:
    if not a:
        return f"{name:<20} {0:>4}  {'-':>9}  {'-':>6}"
    kappa = cohens_kappa(a, b)
    k = "undef" if kappa is None else f"{kappa:.2f}"
    return f"{name:<20} {len(a):>4}  {percent_agreement(a, b):>9.0%}  {k:>6}"


def agreement_report(
    results: list[TrialResult], judgements: list[Judgement], labels: dict[Key, Label]
) -> str:
    """Agreement between each pair of graders, then every judge-human disagreement in full.

    A label or judgement whose instance digest differs from the result's is ignored: it was
    made for a different instance of the same template and seed.
    """
    by_key = {key_of(r): r for r in results}
    judged = {
        key_of(j): j
        for j in judgements
        if key_of(j) in by_key and j.instance_digest == by_key[key_of(j)].instance_digest
    }
    human = {
        k: lab
        for k, lab in labels.items()
        if k in by_key and lab.instance_digest == by_key[k].instance_digest
    }

    def pairs(keys: Iterable[Key], x, y) -> tuple[list[bool], list[bool]]:
        ks = sorted(keys)
        return [x(k) for k in ks], [y(k) for k in ks]

    def rules_says(k: Key) -> bool:
        return by_key[k].rules.passed

    def judge_says(k: Key) -> bool:
        return judged[k].verdict == "pass"

    def human_says(k: Key) -> bool:
        return human[k].verdict == "pass"

    lines = [f"{'graders':<20} {'n':>4}  {'agreement':>9}  {'kappa':>6}"]
    lines.append(
        _row("judge vs human", *pairs(judged.keys() & human.keys(), judge_says, human_says))
    )
    lines.append(_row("rules vs human", *pairs(human.keys(), rules_says, human_says)))
    lines.append(_row("judge vs rules", *pairs(judged.keys(), judge_says, rules_says)))

    disagreements = [
        k for k in sorted(judged.keys() & human.keys()) if judge_says(k) != human_says(k)
    ]
    if disagreements:
        lines.append("\nJudge and human disagree:")
    for k in disagreements:
        j, lab = judged[k], human[k]
        lines.append(f"- {k[0]} seed {k[1]} trial {k[2]}: human {lab.verdict}, judge {j.verdict}")
        if lab.note:
            lines.append(f"    human: {lab.note}")
        lines.append(f"    judge: {' '.join(j.critique.split())}")
    return "\n".join(lines)
