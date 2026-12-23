"""The results table, built from hand-made results."""

from faultline.bench import harness
from faultline.bench.gen import generate
from faultline.bench.graders.fixcheck import FixResult
from faultline.bench.graders.judge import Judgement
from faultline.bench.graders.rules import RuleGrade
from faultline.bench.report import ConfigRun, results_table

TEMPLATES = ["svc-user-missing", "svc-execstart-typo", "perm-data-dir-owner"]


def result(tid, seed, passed, fixed=False, model="m", digest=None):
    inst = generate(tid, seed)
    return harness.TrialResult(
        config="c", template_id=tid, seed=seed, trial=0, split=inst.split,
        category=inst.category, difficulty=inst.difficulty,
        instance_digest=digest or inst.digest, provider="fake", model=model, prompt="p",
        think=False, git_commit="g", image_id="i", stop_reason="submitted", steps=4,
        tool_calls=3, tool_errors=0, prompt_tokens=900, completion_tokens=100, agent_s=1,
        wall_s=1, diagnosis=None, trace="t.jsonl",
        rules=RuleGrade(submitted=True, key_facts=[passed]),
        fix=FixResult(attempted=fixed, verified=fixed),
    )  # fmt: skip


def judgement(r, verdict, model="gemini-x", digest=None):
    return Judgement(
        judge=f"judge_v1-{model}", model=model, prompt="judge_v1", template_id=r.template_id,
        seed=r.seed, trial=r.trial, instance_digest=digest or r.instance_digest, verdict=verdict,
    )  # fmt: skip


def test_one_row_per_config_with_intervals():
    a = [result(t, s, passed=(t != "perm-data-dir-owner")) for t in TEMPLATES for s in (1, 2)]
    table = results_table([ConfigRun("dev-a", a)])
    row = next(line for line in table.splitlines() if line.startswith("| dev-a"))
    # 2 of 3 templates pass every trial: 67%, and the interval is not a point.
    assert "| 3 / 6 | 67% [" in row
    assert "| 4 | 1.0k |" in row
    assert "| svc-user-missing | 2/2 · fix 0/2 |" in table
    assert "Paired" not in table


def test_judge_column_needs_every_trial_judged_for_the_current_digest():
    a = [result(t, 1, passed=True) for t in TEMPLATES]
    partial = [judgement(a[0], "pass"), judgement(a[1], "fail", digest="old")]
    table = results_table([ConfigRun("dev-a", a, partial, "judge_v1-gemini-x")])
    assert "– (1/3 judged)" in table
    full = [judgement(r, "pass") for r in a]
    table = results_table([ConfigRun("dev-a", a, full, "judge_v1-gemini-x")])
    assert table.splitlines()[2].split("|")[5].strip() == "100% [29, 100]"  # exact bound, k=3


def test_self_judged_configs_are_flagged():
    a = [result(t, 1, passed=True, model="gemini-x") for t in TEMPLATES]
    judged = [judgement(r, "pass") for r in a]
    table = results_table([ConfigRun("dev-g", a, judged, "judge_v1-gemini-x")])
    assert "dev-g is judged by its own model" in table


def test_second_config_is_paired_against_the_first():
    a = [result(t, s, passed=False) for t in TEMPLATES for s in (1, 2)]
    b = [result(t, s, passed=True, fixed=True) for t in TEMPLATES[:2] for s in (1, 2)]
    table = results_table([ConfigRun("base", a), ConfigRun("new", b)])
    assert "| new − base | 2 | +100 pp [+100, +100] | +100 pp [+100, +100] |" in table
    assert "| perm-data-dir-owner | 0/2 · fix 0/2 | – |" in table


def test_empty_configs_are_left_out():
    assert results_table([ConfigRun("none", [])]) == "No results."
