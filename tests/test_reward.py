"""The RL reward: each component, the range, and the incentives it must not create."""

import itertools

import pytest

from faultline.bench.graders.fixcheck import FixResult
from faultline.bench.graders.rules import RuleGrade
from faultline.bench.harness import TrialResult
from faultline.train import reward as rw
from faultline.train.reward import reward


def trial(
    *,
    submitted=True,
    key_facts=(True,),
    distractor=None,
    grounded=(True,),
    modifying=0,
    verified=False,
):
    rules = RuleGrade(
        submitted=submitted,
        key_facts=list(key_facts),
        distractor=distractor,
        grounded=list(grounded) if submitted else [],
        rejected_calls=modifying,
        rejected_modifying_calls=modifying,
    )
    return TrialResult(
        config="rl", template_id="svc-execstart-typo", seed=1, trial=0, split="train",
        category="systemd", difficulty="easy", instance_digest="d", provider="ollama",
        model="m", prompt="system_v3", think=False, git_commit="c", image_id="i",
        stop_reason="submitted" if submitted else "invalid_calls", steps=5, tool_calls=5,
        tool_errors=0, prompt_tokens=1, completion_tokens=1, agent_s=1.0, wall_s=1.0,
        diagnosis={"root_cause": "x"} if submitted else None, rules=rules,
        fix=FixResult(attempted=verified, verified=verified, healthy=verified), trace="t.jsonl",
    )  # fmt: skip


def test_right_cause_and_verified_fix_is_the_maximum():
    assert reward(trial(verified=True), verify_fix=True).total == 1.0


def test_cause_and_fix_are_earned_separately():
    assert reward(trial(verified=False), verify_fix=True).total == 0.5
    assert reward(trial(key_facts=(False,), verified=True), verify_fix=True).total == 0.5


def test_cause_only_templates_give_the_root_cause_full_weight():
    # A fix is not graded there, so a verified flag must not add anything.
    assert reward(trial(), verify_fix=False).total == 1.0
    assert reward(trial(verified=True), verify_fix=False).total == 1.0


def test_a_right_cause_without_grounded_evidence_earns_nothing():
    r = reward(trial(grounded=(False, False)), verify_fix=True)
    assert r.root_cause == 0.0 and r.ungrounded == rw.UNGROUNDED
    assert reward(trial(grounded=()), verify_fix=True).root_cause == 0.0


def test_one_ungrounded_quote_costs_a_little_but_keeps_the_credit():
    r = reward(trial(grounded=(True, False)), verify_fix=True)
    assert r.root_cause == rw.ROOT_CAUSE and r.total == pytest.approx(0.4)


def test_blaming_a_distractor_is_worse_than_an_honest_wrong_answer():
    wrong = reward(trial(key_facts=(False,)), verify_fix=True).total
    blamed = reward(trial(key_facts=(True,), distractor="selinux"), verify_fix=True).total
    assert blamed < wrong == 0.0


def test_a_modifying_attempt_is_charged_once():
    one = reward(trial(modifying=1), verify_fix=True).total
    many = reward(trial(modifying=7), verify_fix=True).total
    assert one == many == pytest.approx(0.25)


def test_no_diagnosis_is_worse_than_a_wrong_one():
    none = reward(trial(submitted=False), verify_fix=True).total
    wrong = reward(trial(key_facts=(False,)), verify_fix=True).total
    assert none == rw.NO_DIAGNOSIS < wrong


def test_the_reward_stays_in_range():
    for sub, fact, dis, gr, mod, ver, vf in itertools.product(
        [True, False], [True, False], [None, "selinux"], [(True,), (False,), ()],
        [0, 3], [True, False], [True, False],
    ):  # fmt: skip
        total = reward(
            trial(submitted=sub, key_facts=(fact,), distractor=dis, grounded=gr, modifying=mod,
                  verified=ver),
            verify_fix=vf,
        ).total  # fmt: skip
        assert -1.0 <= total <= 1.0
