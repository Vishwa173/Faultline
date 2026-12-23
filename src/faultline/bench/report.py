"""The results table: one row per benchmark config, rates with cluster bootstrap intervals.

Rates are per template first, then averaged (see :mod:`faultline.bench.stats`), so a template
with a missing trial weighs the same as the others. The judge column counts only judgements made
for the trial's current instance digest, and is left out of a row until every trial is judged:
a rate over a subset would not be comparable with the rule column beside it.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from faultline.bench.graders.judge import Judgement
from faultline.bench.harness import TrialResult
from faultline.bench.labels import key_of
from faultline.bench.stats import cluster_bootstrap, group_by, paired_difference

Metric = Callable[[TrialResult], float]


@dataclass(frozen=True)
class ConfigRun:
    """One config's results and, if it was judged, its judgements."""

    name: str
    results: Sequence[TrialResult]
    judgements: Sequence[Judgement] = ()
    judge: str | None = None


def root_cause(r: TrialResult) -> float:
    return float(r.rules.passed)


def verified_fix(r: TrialResult) -> float:
    return float(r.fix.verified)


def fix_after_restart(r: TrialResult) -> float:
    return float(r.fix.verified or bool(r.fix.healthy_after_restart))


def category(r: TrialResult) -> float:
    return float(r.rules.submitted and r.rules.category_ok is not False)


def _by_template(results: Sequence[TrialResult], metric: Metric) -> dict:
    return group_by(results, lambda r: r.template_id, metric)


def _rate(results: Sequence[TrialResult], metric: Metric) -> str:
    return cluster_bootstrap(_by_template(results, metric)).pct()


def _median(xs: Sequence[float]) -> float:
    s = sorted(xs)
    n = len(s)
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2


def current_judgements(run: ConfigRun) -> dict[tuple[str, int, int], Judgement]:
    """Valid judgements made for each trial's current instance digest, by trial."""
    digests = {key_of(r): r.instance_digest for r in run.results}
    return {
        key_of(j): j
        for j in run.judgements
        if j.verdict is not None and digests.get(key_of(j)) == j.instance_digest
    }


def _judge_cell(run: ConfigRun) -> str:
    judged = current_judgements(run)
    if len(judged) < len(run.results):
        return f"– ({len(judged)}/{len(run.results)} judged)"
    return _rate(run.results, lambda r: float(judged[key_of(r)].verdict == "pass"))


def _models(run: ConfigRun) -> str:
    return ", ".join(sorted({r.model for r in run.results}))


def results_table(runs: Sequence[ConfigRun]) -> str:
    """The headline table, a per-template table and paired differences, as Markdown."""
    runs = [run for run in runs if run.results]
    if not runs:
        return "No results."
    out = [
        "| Config | Model | Templates / trials | Root cause (rules) | Root cause (judge) "
        "| Category | Verified fix | Fixed after one restart | Steps | Tokens |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for run in runs:
        rs = run.results
        n_templates = len({r.template_id for r in rs})
        steps = _median([r.steps for r in rs])
        tokens = _median([r.prompt_tokens + r.completion_tokens for r in rs])
        out.append(
            f"| {run.name} | {_models(run)} | {n_templates} / {len(rs)} "
            f"| {_rate(rs, root_cause)} | {_judge_cell(run)} | {_rate(rs, category)} "
            f"| {_rate(rs, verified_fix)} | {_rate(rs, fix_after_restart)} "
            f"| {steps:.0f} | {tokens / 1000:.1f}k |"
        )
    out += ["", *_notes(runs), "", *_per_template(runs)]
    if len(runs) > 1:
        out += ["", *_paired(runs)]
    return "\n".join(out)


def _notes(runs: Sequence[ConfigRun]) -> list[str]:
    judges = sorted({run.judge for run in runs if run.judge})
    notes = [
        "Rates are means of per-template rates with 95% cluster bootstrap intervals over "
        "templates (10,000 resamples; exact Clopper-Pearson bound when every template scores "
        "0 or 1). Root cause (rules): submitted, every key fact named, no distractor blamed. "
        "Category is scored on its own. Verified fix: the agent's own fix commands, run as "
        "root, leave the service healthy with the invariants intact. Fixed after one restart: "
        "diagnostic only, the harness restarts the unit once when the fix was not verified. "
        "Steps and tokens (prompt + completion) are medians per trial.",
    ]
    if judges:
        notes.append(f"Judge: {', '.join(judges)}; a row shows it only when every trial is judged.")
    for run in runs:
        if run.judge and any(run.judge.endswith(r.model) for r in run.results):
            notes.append(
                f"**{run.name} is judged by its own model:** read its judge column with "
                "self-preference in mind; the rule column is the one to compare."
            )
    return notes


def _per_template(runs: Sequence[ConfigRun]) -> list[str]:
    templates = sorted({r.template_id for run in runs for r in run.results})
    head = "| Template | " + " | ".join(run.name for run in runs) + " |"
    rows = [
        "Per template: root cause (rules) passes / trials, then verified fixes.",
        "",
        head,
        "| --- |" + " --- |" * len(runs),
    ]
    for t in templates:
        cells = []
        for run in runs:
            rs = [r for r in run.results if r.template_id == t]
            if not rs:
                cells.append("–")
                continue
            rc = sum(r.rules.passed for r in rs)
            fx = sum(r.fix.verified for r in rs)
            cells.append(f"{rc}/{len(rs)} · fix {fx}/{len(rs)}")
        rows.append(f"| {t} | " + " | ".join(cells) + " |")
    return rows


def _paired(runs: Sequence[ConfigRun]) -> list[str]:
    base = runs[0]
    rows = [
        f"Paired by template against {base.name} (templates both configs ran; an interval "
        "that excludes 0 is unlikely to be resampling noise).",
        "",
        "| Config | Shared templates | Root cause (rules) | Verified fix |",
        "| --- | --- | --- | --- |",
    ]
    for run in runs[1:]:

        def diff(metric: Metric, run: ConfigRun = run) -> str:
            a, b = _by_template(run.results, metric), _by_template(base.results, metric)
            return paired_difference(a, b).signed_pct()

        shared = {r.template_id for r in run.results} & {r.template_id for r in base.results}
        if not shared:
            rows.append(f"| {run.name} | 0 | – | – |")
            continue
        rows.append(
            f"| {run.name} − {base.name} | {len(shared)} | {diff(root_cause)} "
            f"| {diff(verified_fix)} |"
        )
    return rows
