"""LLM judge, hand labels and grader agreement, with the judge model faked."""

import json

import pytest

from faultline.backends import ModelResponse, ToolCall, Usage
from faultline.bench import harness
from faultline.bench.gen import generate
from faultline.bench.graders import judge as J
from faultline.bench.graders.fixcheck import FixResult
from faultline.bench.graders.rules import RuleGrade
from faultline.bench.labels import (
    Label,
    agreement_report,
    append_label,
    key_of,
    load_labels,
    pick_unlabelled,
)

INST = generate("svc-user-missing", 3)


def diagnosis(root_cause="The unit sets a user that does not exist."):
    return {
        "root_cause": root_cause,
        "category": "systemd",
        "evidence": [{"source": "journalctl -u x", "quote": "217/USER"}],
        "fix": [],
        "verify": "systemctl status x",
        "confidence": "high",
    }


class ScriptedJudge:
    """Replies with the given responses in order and records every request."""

    model = "fake-judge"

    def __init__(self, *replies):
        self.replies = list(replies)
        self.requests = []

    def complete(self, messages, tools=None):
        self.requests.append((messages, tools))
        reply = self.replies.pop(0)
        if isinstance(reply, str):
            return ModelResponse(content=reply, usage=Usage(100, 5))
        call = ToolCall("c1", J.VERDICT_TOOL, json.dumps(reply), reply)
        return ModelResponse(content=None, tool_calls=[call], usage=Usage(100, 20))


def verdict(v="pass", critique="Same user, same reason."):
    return {"critique": critique, "verdict": v}


def test_judge_records_the_verdict_and_critique():
    backend = ScriptedJudge(verdict("pass"))
    j = J.judge(INST, diagnosis(), backend, trial=2)
    assert (j.verdict, j.critique, j.attempts) == ("pass", "Same user, same reason.", 1)
    assert (j.template_id, j.seed, j.trial) == ("svc-user-missing", 3, 2)
    assert j.judge == "judge_v1-fake-judge" and j.instance_digest == INST.digest
    assert (j.prompt_tokens, j.completion_tokens) == (100, 20)


def test_judge_sees_ground_truth_and_distractors_but_not_key_facts():
    backend = ScriptedJudge(verdict())
    J.judge(INST, diagnosis("my root cause text"), backend)
    (messages, tools) = backend.requests[0]
    case = messages[1]["content"]
    assert "my root cause text" in case and INST.user_report in case
    assert " ".join(INST.ground_truth.root_cause.split()) in case
    assert all(d in case for d in INST.ground_truth.distractors)
    assert "217, unknown user" not in case  # the rule grader's alias list stays hidden
    assert tools == [J.VERDICT_SCHEMA]
    assert "critique" in J.VERDICT_SCHEMA["function"]["parameters"]["properties"]


def test_critique_comes_before_the_verdict_in_the_schema():
    # Models fill arguments in schema order: reasoning first, then the decision.
    props = list(J.VERDICT_SCHEMA["function"]["parameters"]["properties"])
    assert props == ["critique", "verdict"]


def test_missing_diagnosis_fails_without_a_model_call():
    backend = ScriptedJudge()
    j = J.judge(INST, None, backend)
    assert j.verdict == "fail" and backend.requests == []


def test_judge_retries_text_and_invalid_replies_then_gives_up():
    backend = ScriptedJudge("I think it passes.", {"verdict": "maybe"}, verdict("fail"))
    assert J.judge(INST, diagnosis(), backend).verdict == "fail"
    backend = ScriptedJudge("no", "still no", {"critique": "x"})
    j = J.judge(INST, diagnosis(), backend)
    assert j.verdict is None and j.attempts == 3 and "invalid" in j.error


def result(inst, trial=0, passed=True, root_cause="x", digest=None) -> harness.TrialResult:
    return harness.TrialResult(
        config="dev", template_id=inst.template_id, seed=inst.seed, trial=trial,
        split=inst.split, category=inst.category, difficulty=inst.difficulty,
        instance_digest=digest or inst.digest, provider="fake", model="m", prompt="p",
        think=False, git_commit="c", image_id="i", stop_reason="submitted", steps=1,
        tool_calls=1, tool_errors=0, prompt_tokens=1, completion_tokens=1, agent_s=1, wall_s=1,
        diagnosis=diagnosis(root_cause), trace="t.jsonl",
        rules=RuleGrade(submitted=True, key_facts=[passed]),
        fix=FixResult(attempted=False),
    )  # fmt: skip


def write_results(out_dir, results):
    for r in results:
        p = out_dir / r.template_id / f"{r.seed}-{r.trial}.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(r.model_dump_json())


def test_judge_results_is_resumable_and_skips_changed_templates(tmp_path):
    other = generate("svc-execstart-typo", 0)
    write_results(tmp_path, [result(INST), result(other), result(INST, 1, digest="old")])
    backend = ScriptedJudge(verdict("pass"), verdict("fail"))
    judged, errors = J.judge_results(tmp_path, backend, progress=lambda line: None)
    assert sorted(j.verdict for j in judged) == ["fail", "pass"]
    assert len(errors) == 1 and "template changed" in errors[0]
    # Nothing left to judge but the changed one: no further model calls.
    judged, _ = J.judge_results(tmp_path, ScriptedJudge(), progress=lambda line: None)
    assert len(judged) == 2
    # Run results are still the only files load_results sees.
    assert len(harness.load_results(tmp_path)) == 3


def test_a_rerun_trial_is_judged_again(tmp_path):
    # Judged while the template was older; the harness has since rerun the trial.
    write_results(tmp_path, [result(INST, digest="old")])
    old = J.judge(INST, diagnosis(), ScriptedJudge(verdict("pass")))
    path = J.judgement_path(tmp_path, "judge_v1-fake-judge", INST.template_id, INST.seed, 0)
    path.parent.mkdir(parents=True)
    path.write_text(old.model_copy(update={"instance_digest": "old"}).model_dump_json())
    write_results(tmp_path, [result(INST)])
    judged, errors = J.judge_results(tmp_path, ScriptedJudge(verdict("fail")), progress=print)
    assert errors == [] and [(j.verdict, j.instance_digest) for j in judged] == [
        ("fail", INST.digest)
    ]


def test_failed_judgements_are_not_saved(tmp_path):
    write_results(tmp_path, [result(INST)])
    _, errors = J.judge_results(tmp_path, ScriptedJudge("a", "b", "c"), progress=lambda line: None)
    assert errors and J.load_judgements(tmp_path, "judge_v1-fake-judge") == []


def make_label(r, v, note=""):
    return Label(
        config="dev", template_id=r.template_id, seed=r.seed, trial=r.trial,
        instance_digest=r.instance_digest, verdict=v, note=note, root_cause="x",
    )  # fmt: skip


def test_labels_append_and_a_relabel_replaces(tmp_path):
    path = tmp_path / "labels" / "dev.jsonl"
    r = result(INST)
    append_label(path, make_label(r, "fail"))
    append_label(path, make_label(r, "pass"))
    labels = load_labels(path)
    assert len(labels) == 1 and labels[(INST.template_id, 3, 0)].verdict == "pass"
    assert labels[(INST.template_id, 3, 0)].labelled_at


def test_pick_spreads_across_templates_and_skips_labelled():
    a = [result(generate("svc-user-missing", s)) for s in range(5)]
    b = [result(generate("svc-execstart-typo", s)) for s in range(5)]
    picked = pick_unlabelled(a + b, {}, 4)
    assert (
        sorted(r.template_id for r in picked)
        == ["svc-execstart-typo"] * 2 + ["svc-user-missing"] * 2
    )
    labelled = {key_of(r): make_label(r, "pass") for r in a}
    assert all(r.template_id == "svc-execstart-typo" for r in pick_unlabelled(a + b, labelled, 9))
    # A label for an older run of the same trial does not count.
    rerun = [result(generate("svc-user-missing", 0), digest="new")]
    assert pick_unlabelled(rerun, labelled, 9) == rerun
    assert pick_unlabelled(a + b, {}, 4) == picked  # same seed, same order


def test_agreement_report_counts_pairs_and_lists_disagreements():
    insts = [generate("svc-user-missing", s) for s in range(4)]
    results = [result(i, passed=p) for i, p in zip(insts, [True, True, False, False], strict=True)]
    judgements = [
        J.Judgement(judge="j", model="m", prompt="p", template_id=i.template_id, seed=i.seed,
                    trial=0, instance_digest=i.digest, verdict=v, critique=f"critique {i.seed}")
        for i, v in zip(insts, ["pass", "fail", "fail", "fail"], strict=True)
    ]  # fmt: skip
    labels = {
        (r.template_id, r.seed, 0): make_label(r, v, note="vague")
        for r, v in zip(results, ["pass", "pass", "fail", "fail"], strict=True)
    }
    report = agreement_report(results, judgements, labels)
    lines = report.splitlines()
    assert lines[1].split()[-3:] == ["4", "75%", "0.50"]  # judge vs human
    assert lines[2].split()[-3:] == ["4", "100%", "1.00"]  # rules vs human
    assert "svc-user-missing seed 1 trial 0: human pass, judge fail" in report
    assert "human: vague" in report and "judge: critique 1" in report


def test_agreement_ignores_labels_for_a_different_instance():
    r = result(INST)
    stale = make_label(r, "pass").model_copy(update={"instance_digest": "old"})
    report = agreement_report([r], [], {stale.key: stale})
    assert report.splitlines()[2].split()[-3:] == ["0", "-", "-"]


@pytest.mark.parametrize("prompt", ["judge_v1"])
def test_judge_prompt_loads(prompt):
    from faultline.prompts import load_prompt

    assert "submit_verdict" in load_prompt(prompt)
