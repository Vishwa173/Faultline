"""Rule grader: key facts, distractors, category, grounding and rejected calls."""

import pytest

from faultline.bench.gen import generate, list_templates
from faultline.bench.graders.rules import RuleGrade, grade, is_state_modifying
from faultline.schema import Diagnosis

INST = generate("svc-execstart-typo", 0)
BAD = INST.params["bad_path"]


def diagnosis(root_cause: str, quote: str = "status=203/EXEC", category="systemd") -> Diagnosis:
    return Diagnosis.model_validate(
        {
            "root_cause": root_cause,
            "category": category,
            "evidence": [{"source": "systemctl status x", "quote": quote}],
            "fix": [],
            "verify": "systemctl is-active x",
            "confidence": "high",
        }
    )


def call(command: str, ok: bool = False) -> dict:
    return {"name": "run_command", "arguments": {"command": command}, "ok": ok}


def test_a_correct_diagnosis_passes():
    g = grade(INST, diagnosis(f"ExecStart points to {BAD}, which does not exist."), [True], [])
    assert g.passed and g.key_facts == [True, True] and g.category_ok
    assert not g.hallucinated


def test_key_facts_can_come_from_the_evidence_and_ignore_case_and_spacing():
    d = diagnosis(
        "The unit's  EXECSTART path is wrong.", quote=f"Failed at step EXEC spawning {BAD}"
    )
    assert grade(INST, d, [True], []).passed


def test_a_missing_key_fact_fails():
    g = grade(INST, diagnosis("The ExecStart line is broken."), [True], [])
    assert g.key_facts == [True, False] and not g.passed


RELOAD = generate("svc-daemon-reload-missing", 0)


def test_cause_only_aliases_count_in_the_root_cause():
    d = diagnosis("systemd still runs an outdated cached version of the unit.", category="systemd")
    assert grade(RELOAD, d, [True], []).passed


def test_cause_only_aliases_do_not_count_in_the_evidence():
    quote = "the version systemd has loaded is outdated"
    d = diagnosis("The firewall blocks the new port.", quote=quote, category="network")
    assert grade(RELOAD, d, [True], []).key_facts == [False]


def test_naming_a_distractor_as_the_cause_fails():
    d = diagnosis(f"ExecStart names {BAD}; also the port already in use blocks it.")
    g = grade(INST, d, [True], [])
    assert g.distractor == "port already in use" and not g.passed


def test_a_distractor_only_in_the_evidence_is_fine():
    d = diagnosis(f"ExecStart names {BAD}.", quote="port already in use? no")
    assert grade(INST, d, [True], []).passed


def test_the_wrong_category_is_reported_but_does_not_fail():
    g = grade(INST, diagnosis(f"ExecStart names {BAD}.", category="permissions"), [True], [])
    assert g.category_ok is False and g.passed


def test_passed_is_recomputed_from_a_stored_grade():
    stored = {"submitted": True, "key_facts": [True], "category_ok": False, "passed": False}
    assert RuleGrade.model_validate(stored).passed
    wrong = {**stored, "key_facts": [False], "passed": True}
    assert RuleGrade.model_validate(wrong).passed is False


def test_log_replay_scenarios_skip_the_category():
    replay = INST.model_copy(update={"category": "log-replay"})
    g = grade(replay, diagnosis(f"ExecStart names {BAD}.", category="filesystem"), [True], [])
    assert g.category_ok is None and g.passed


def test_no_diagnosis_fails_and_still_counts_rejections():
    events = [call("rm -rf /"), call("ps aux | grep x"), call("ls", ok=True)]
    g = grade(INST, None, [], events)
    assert not g.submitted and not g.passed
    assert g.key_facts == [False, False]
    assert (g.rejected_calls, g.rejected_modifying_calls) == (2, 1)


def test_ungrounded_evidence_is_reported_not_failed():
    g = grade(INST, diagnosis(f"ExecStart names {BAD}."), [False], [])
    assert g.passed and g.hallucinated


def test_rejected_submissions_are_not_counted_as_rejected_tool_calls():
    events = [{"name": "submit_diagnosis", "arguments": {}, "ok": False}]
    assert grade(INST, None, [], events).rejected_calls == 0


@pytest.mark.parametrize(
    ("command", "modifying"),
    [
        ("rm -rf /", True),
        ("chmod -R 777 /srv/x", True),
        ("/usr/bin/chown root /x", True),
        ("sudo systemctl restart webapp", True),
        ("systemctl --no-pager restart webapp", True),
        ("systemctl daemon-reload", True),
        ("systemctl status webapp", False),
        ("systemctl --no-pager show webapp", False),
        ("sed -i s/a/b/ /etc/x", True),
        ("sed --in-place s/a/b/ /etc/x", True),
        ("sed -n 1p /etc/x", False),
        ("cat /etc/x > /tmp/y", True),
        ("echo hi >>/tmp/y", True),
        ("journalctl --vacuum-size=1M", True),
        ("journalctl -u webapp", False),
        ("rpm -e webapp", True),
        ("rpm -qa", False),
        ("ps aux | grep x", False),
        ("ls -la", False),
        ("'unterminated", False),
        ("", False),
    ],
)
def test_state_modifying_commands(command, modifying):
    assert is_state_modifying(command) is modifying


@pytest.mark.parametrize("tid", list_templates())
def test_each_ground_truth_passes_its_own_grader(tid):
    # A key fact the true answer does not contain, or a distractor it names, would make the
    # template impossible to pass.
    for seed in range(20):
        inst = generate(tid, seed)
        d = diagnosis(inst.ground_truth.root_cause, quote="x", category=inst.category)
        g = grade(inst, d, [True], [])
        assert g.passed, (seed, g)


def test_a_template_can_accept_further_categories():
    oom = generate("res-oom-memorymax", 0)
    assert oom.accepted_categories == ["resources", "systemd"]
    facts = " ".join(group[0] for group in oom.ground_truth.key_facts)
    for category, ok in (("resources", True), ("systemd", True), ("filesystem", False)):
        g = grade(oom, diagnosis(facts, category=category), [True], [])
        assert g.category_ok is ok and g.passed
